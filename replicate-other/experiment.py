import argparse
import gzip
import json
import os
import time
import urllib.request

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# settings
EPOCHS = 100
LEARNING_RATES = [0.002, 0.001, 0.0005, 0.0002]
SEEDS = [0, 1, 2]
ROWS = ["a50", "a100", "a200", "frozen", "quine", "quine_rel"]
BATCH = 10
TABLE_STD = 0.1
LOG_EVERY = 5
B_HIDDEN = 25
B_EPOCHS = 3
NOISE_LEVELS = [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1, 3, 10, 30]
NOISE_DRAWS = 5

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "data")
RESULTS_DIR = os.path.join(HERE, "results")
MNIST_URL = "https://ossci-datasets.s3.amazonaws.com/mnist/"

torch.set_num_threads(1)


def download(name):
    path = os.path.join(DATA_DIR, name)
    if not os.path.exists(path):
        print("downloading", name)
        urllib.request.urlretrieve(MNIST_URL + name, path)
    return path


def read_images(name):
    with gzip.open(download(name)) as f:
        pixels = np.frombuffer(f.read(), dtype=np.uint8, offset=16)  # skip the 16 byte header
    return torch.tensor(pixels.reshape(-1, 784).astype(np.float32)) / 255


def read_labels(name):
    with gzip.open(download(name)) as f:
        labels = np.frombuffer(f.read(), dtype=np.uint8, offset=8)  # skip the 8 byte header
    return torch.tensor(labels.astype(np.int64))


def load_mnist():
    os.makedirs(DATA_DIR, exist_ok=True)
    train_x = read_images("train-images-idx3-ubyte.gz")
    train_y = read_labels("train-labels-idx1-ubyte.gz")
    test_x = read_images("t10k-images-idx3-ubyte.gz")
    test_y = read_labels("t10k-labels-idx1-ubyte.gz")
    assert len(train_x) == len(train_y) == 60000
    assert len(test_x) == len(test_y) == 10000
    return train_x, train_y, test_x, test_y


# network B: the small MNIST classifier that A will try to copy
class SmallMLP(nn.Module):
    def __init__(self, hidden=B_HIDDEN):
        super().__init__()
        self.fc1 = nn.Linear(784, hidden)
        self.fc2 = nn.Linear(hidden, 10)

    def forward(self, x):
        return self.fc2(F.relu(self.fc1(x)))


def train_b(model, train_x, train_y, epochs=B_EPOCHS):
    opt = torch.optim.Adam(model.parameters(), lr=0.001)
    for epoch in range(epochs):
        order = torch.randperm(len(train_x))
        for i in range(0, len(train_x), 64):
            idx = order[i:i + 64]
            loss = F.cross_entropy(model(train_x[idx]), train_y[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()


def test_accuracy(model, test_x, test_y):
    with torch.no_grad():
        guesses = model(test_x).argmax(dim=1)
    return (guesses == test_y).float().mean().item()


def rebuild_b(vector, test_x, test_y):
    # put a list of numbers back into a fresh copy of B and test it
    b = SmallMLP()
    nn.utils.vector_to_parameters(vector, b.parameters())
    return test_accuracy(b, test_x, test_y)


def noise_curve(b_vector, test_x, test_y):
    # add random noise to B so that error / size equals each level, then see how accurate B still is
    size = (b_vector ** 2).sum()
    curve = []
    for level in NOISE_LEVELS:
        scores = []
        corrs = []
        for draw in range(NOISE_DRAWS):
            noise = torch.randn_like(b_vector)
            noise = noise * torch.sqrt(level * size / (noise ** 2).sum())
            scores.append(rebuild_b(b_vector + noise, test_x, test_y))
            corrs.append(measure(b_vector + noise, b_vector)["corr"])
        print(f"noise level {level:<6}  accuracy {np.mean(scores):.3f}  corr {np.mean(corrs):.3f}")
        curve.append({"level": level, "accuracy": float(np.mean(scores)), "std": float(np.std(scores)),
                      "corr": float(np.mean(corrs))})
    return curve


# network A: the paper's quine design. a fixed random table gives each position its own row,
# then two SELU layers and one output, no biases
class Copier(nn.Module):
    def __init__(self, n_positions, width=100):
        super().__init__()
        self.register_buffer("table", torch.randn(n_positions, width) * TABLE_STD)
        self.fc1 = nn.Linear(width, width, bias=False)
        self.fc2 = nn.Linear(width, width, bias=False)
        self.out = nn.Linear(width, 1, bias=False)
        # He initialization, like the paper
        nn.init.kaiming_normal_(self.fc1.weight, nonlinearity="relu")
        nn.init.kaiming_normal_(self.fc2.weight, nonlinearity="relu")
        nn.init.kaiming_normal_(self.out.weight, nonlinearity="linear")

    def forward(self, positions):
        x = F.selu(self.table[positions])
        x = F.selu(self.fc1(x))
        x = F.selu(self.fc2(x))
        return self.out(x).squeeze(-1)

    def predict_all(self):
        with torch.no_grad():
            positions = torch.arange(len(self.table))
            return torch.cat([self(p) for p in positions.split(4096)])


def own_weights(model):
    # all of A's weights in one list, in the same order as its table rows
    return torch.cat([model.fc1.weight.flatten(), model.fc2.weight.flatten(), model.out.weight.flatten()])


def quine_size(width):
    return 2 * width * width + width


def measure(pred, target):
    error = ((pred - target) ** 2).sum().item()
    size = (target ** 2).sum().item()
    corr = torch.corrcoef(torch.stack([pred, target]))[0, 1].item()
    return {"copy_error": error, "relative_error": error / size, "corr": corr,
            "mean_abs_target": target.abs().mean().item()}


def measure_layers(pred, target, b):
    # the same numbers for each layer of B
    layers = {}
    start = 0
    for name, p in b.named_parameters():
        end = start + p.numel()
        layers[name] = measure(pred[start:end], target[start:end])
        start = end
    return layers


def log(model, target, epoch, name, start):
    if target is None:
        target = own_weights(model).detach()
    m = measure(model.predict_all(), target)
    m["epoch"] = epoch
    print(f"[{name}] epoch {epoch:3d}  relative error {m['relative_error']:.4f}  "
          f"corr {m['corr']:+.3f}  mean|target| {m['mean_abs_target']:.4f}  {time.time() - start:5.0f}s",
          flush=True)
    return m


def train_copier(model, target, epochs, name, lr, relative=False):
    # target=None means the network copies itself (a quine)
    opt = torch.optim.Adamax(model.parameters(), lr=lr)
    start = time.time()
    history = [log(model, target, 0, name, start)]
    for epoch in range(1, epochs + 1):
        goal = target
        if goal is None:
            goal = own_weights(model).detach()  # like the paper: freeze a copy of the weights each epoch
        for positions in torch.randperm(len(model.table)).split(BATCH):
            pred = model(positions)
            if relative:
                w = own_weights(model)  # no detach, so the gradient also moves the target
                loss = ((pred - w[positions]) ** 2).sum() / (w ** 2).sum()
            else:
                loss = ((pred - goal[positions]) ** 2).sum()
            opt.zero_grad()
            loss.backward()
            opt.step()
        if epoch % LOG_EVERY == 0 or epoch == epochs:
            history.append(log(model, target, epoch, name, start))
    return history


def save(folder, name, data):
    os.makedirs(folder, exist_ok=True)
    with open(os.path.join(folder, name + ".json"), "w") as f:
        json.dump(data, f, indent=1)


def run(seed, rows, epochs, lr):
    # every learning rate gets its own folder, like results/lr0.002/seed0
    name = f"lr{lr}"
    if epochs != EPOCHS:
        name += f"_ep{epochs}"
    folder = os.path.join(RESULTS_DIR, name, f"seed{seed}")

    train_x, train_y, test_x, test_y = load_mnist()

    torch.manual_seed(seed)
    b = SmallMLP()
    train_b(b, train_x, train_y)
    b_vector = nn.utils.parameters_to_vector(b.parameters()).detach()
    b_info = {
        "params": len(b_vector),
        "accuracy": test_accuracy(b, test_x, test_y),
        "rebuilt_from_itself": rebuild_b(b_vector, test_x, test_y),
        "all_zero_accuracy": rebuild_b(torch.zeros_like(b_vector), test_x, test_y),
    }
    print("B:", b_info)
    save(folder, "b", b_info)
    save(folder, "noise", noise_curve(b_vector, test_x, test_y))

    for row in rows:
        torch.manual_seed(seed)  # every row starts from the same random numbers
        if row in ["a50", "a100", "a200"]:
            a = Copier(len(b_vector), width=int(row[1:]))
            history = train_copier(a, b_vector, epochs, row, lr)
            pred = a.predict_all()
            result = {
                "layers": measure_layers(pred, b_vector, b),
                "rebuilt_accuracy": rebuild_b(pred, test_x, test_y),
            }
            torch.save({"pred": pred, "target": b_vector}, os.path.join(folder, row + ".pt"))
        else:
            a = Copier(quine_size(100), width=100)
            if row == "frozen":
                history = train_copier(a, own_weights(a).detach(), epochs, row, lr)
            elif row == "quine":
                history = train_copier(a, None, epochs, row, lr)
            else:
                history = train_copier(a, None, epochs, row, lr, relative=True)
            result = {}
        result["trainable_weights"] = sum(p.numel() for p in a.parameters())
        result["history"] = history
        result["final"] = history[-1]
        save(folder, row, result)


if __name__ == "__main__":
    # python experiment.py               -> every learning rate, seed and row
    # python experiment.py --lr 0.0005   -> only one learning rate
    # python experiment.py --seed 1      -> only seed 1
    # python experiment.py --epochs 300  -> train for longer
    # python experiment.py --quick       -> 2 epochs, just to check that everything runs
    parser = argparse.ArgumentParser()
    parser.add_argument("--lr", type=float)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--rows", nargs="+", default=ROWS)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()

    epochs = args.epochs
    if args.quick:
        epochs = 2
        RESULTS_DIR = os.path.join(HERE, "results_quick")

    learning_rates = LEARNING_RATES
    if args.lr is not None:
        learning_rates = [args.lr]

    seeds = SEEDS
    if args.seed is not None:
        seeds = [args.seed]

    for lr in learning_rates:
        for seed in seeds:
            run(seed, args.rows, epochs, lr)
