# Armita's auxiliary quine on MNIST: the "Making regeneration work" cell of Fix_NN_Quine.ipynb
# as a plain script, with a fixed seed, that saves the weights so the demo can use them.
#   python lineage.py --out ../demo/build/lineage
import argparse
import gzip
import os
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.nn.utils import parameters_to_vector
from torch.utils.data import DataLoader, TensorDataset

HERE = os.path.dirname(os.path.abspath(__file__))
# the MNIST files that replicate-other/experiment.py downloads
MNIST_DIR = os.path.join(HERE, "..", "replicate-other", "data")

temperature = 0.01  # softmax temperature, from the paper
gamma = 0.01  # lambda, how much the task loss counts
layer_slices = [slice(0, 10000), slice(10000, 20000), slice(20000, 21100)]  # where fc1, fc2, fc3 sit in the weight vector
layer_shapes = [(100, 100), (100, 100), (11, 100)]
layer_norms = [(100 / 3) ** 0.5, (100 / 3) ** 0.5, (11 / 3) ** 0.5]  # size of each layer at PyTorch's default init


def read_images(name):
    with gzip.open(os.path.join(MNIST_DIR, name)) as f:
        pixels = np.frombuffer(f.read(), dtype=np.uint8, offset=16)  # skip the 16 byte header
    return torch.tensor(pixels.reshape(-1, 784).astype(np.float32)) / 255


def read_labels(name):
    with gzip.open(os.path.join(MNIST_DIR, name)) as f:
        labels = np.frombuffer(f.read(), dtype=np.uint8, offset=8)  # skip the 8 byte header
    return torch.tensor(labels.astype(np.int64))


class SemiQuine(torch.nn.Module):
    # the notebook's network, here only used for its starting weights
    def __init__(self):
        super().__init__()
        self.fc1 = torch.nn.Linear(100, 100, bias=False)
        self.fc2 = torch.nn.Linear(100, 100, bias=False)
        self.fc3 = torch.nn.Linear(100, 11, bias=False)


def fixed_norm(weights):
    # rescale every layer to its fixed size, so only the direction of the weights matters
    return torch.cat([weights[s] * c / weights[s].norm() for s, c in zip(layer_slices, layer_norms)])


def quine_forward(weights, x_coor, x_image):
    w = fixed_norm(weights)
    W1, W2, W3 = [w[s].view(shape) for s, shape in zip(layer_slices, layer_shapes)]
    x = F.selu(torch.cat((x_coor, x_image), dim=1))
    out = F.selu(F.selu(x @ W1.T) @ W2.T) @ W3.T
    return out[:, :-1] / temperature, out[:, -1]  # class scores, predicted weight


def child_of(weights, coords):
    # the weights this network predicts for itself = the weights of its child
    return quine_forward(weights, coords, torch.zeros_like(coords))[1]


def copy_loss(child, parent):
    return (fixed_norm(child) - fixed_norm(parent)).pow(2).sum()


@torch.no_grad()
def accuracy_of(weights, test_proj, test_y):
    logits, _ = quine_forward(weights, torch.zeros(len(test_proj), 50), test_proj)
    return 100 * (logits.argmax(dim=1) == test_y).float().mean().item()


@torch.no_grad()
def lineage(weights, coords, generations):
    # generation 0 is the network itself, then its child, grandchild, ...
    family = [weights.detach().clone()]
    for g in range(generations):
        family.append(child_of(family[-1], coords))
    return family


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default=os.path.join(HERE, "results"))
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)

    train_x = read_images("train-images-idx3-ubyte.gz")
    train_y = read_labels("train-labels-idx1-ubyte.gz")
    test_x = read_images("t10k-images-idx3-ubyte.gz")
    test_y = read_labels("t10k-labels-idx1-ubyte.gz")

    # the two fixed random projections, as in the notebook
    torch.manual_seed(args.seed)
    normal_mat_img = torch.randn(784, 50) / 28
    normal_mat_coor = torch.randn(21100, 50) * 0.1
    train_proj = train_x @ normal_mat_img
    test_proj = test_x @ normal_mat_img

    generations_to_train = 5
    add_generation_every = 4  # one more generation in the loss every 4 epochs
    copy_weight = 10  # how much the copy loss counts compared to the task loss
    loader = DataLoader(TensorDataset(train_proj, train_y), batch_size=100, shuffle=True)
    weights = parameters_to_vector(SemiQuine().parameters()).detach().clone().requires_grad_(True)
    optimizer = torch.optim.Adamax([weights], lr=0.0005)

    log = []
    start = time.time()
    for epoch in range(args.epochs):
        trained_generations = min(generations_to_train, 1 + epoch // add_generation_every)
        # in the last 20 epochs the lr goes down to 0, so training ends calm
        for group in optimizer.param_groups:
            group["lr"] = 0.0005 * min(1, (args.epochs - epoch) / 20)
        for step, (data, target) in enumerate(loader):
            zeros = torch.zeros(len(target), 50)
            logits, _ = quine_forward(weights, zeros, data)
            loss = gamma * F.cross_entropy(logits, target, reduction="sum")
            parent = weights
            for generation in range(trained_generations):
                child = child_of(parent, normal_mat_coor)
                child_logits, _ = quine_forward(child, zeros, data)
                loss = loss + gamma * F.cross_entropy(child_logits, target, reduction="sum")
                loss = loss + copy_weight * len(target) / 21100 * copy_loss(child, parent)
                parent = child
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            if epoch == 0 and (step + 1) % 100 == 0:
                print(f"  epoch 1, step {step + 1}/{len(loader)}: {time.time() - start:.0f} s", flush=True)

        family = lineage(weights, normal_mat_coor, generations_to_train)
        accuracies = [accuracy_of(w, test_proj, test_y) for w in family]
        log.append({"epoch": epoch + 1, "generations": trained_generations, "accuracy": accuracies})
        print(f"epoch {epoch + 1}/{args.epochs} (training {trained_generations} generations, {time.time() - start:.0f} s): "
              + ", ".join(f"{a:.1f}%" for a in accuracies), flush=True)
        # saved every epoch, so the demo can be built before training ends
        torch.save({"epoch": epoch + 1, "epochs": args.epochs, "seed": args.seed, "weights": weights.detach().clone(),
                    "proj_img": normal_mat_img, "proj_coor": normal_mat_coor, "log": log},
                   os.path.join(args.out, "last.pt"))

    # generations 6 to 10 were never in the loss: do they keep reading digits on their own?
    family = lineage(weights, normal_mat_coor, 10)
    final = [accuracy_of(w, test_proj, test_y) for w in family]
    print("final: " + ", ".join(f"generation {g}: {a:.2f}%" for g, a in enumerate(final)), flush=True)
    torch.save({"epoch": args.epochs, "epochs": args.epochs, "seed": args.seed, "weights": weights.detach().clone(),
                "proj_img": normal_mat_img, "proj_coor": normal_mat_coor, "log": log, "final_accuracy": final},
               os.path.join(args.out, "lineage.pt"))
    print(f"done in {time.time() - start:.0f} s", flush=True)


if __name__ == "__main__":
    main()
