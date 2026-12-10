# Saves numbers from the team's PyTorch code, so test_engine.js can check that
# demo/js/quine.js computes the same things.
# run from demo/:  ../.venv/Scripts/python.exe test/make_fixtures.py

import base64
import importlib.util
import json
import os

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
torch.set_num_threads(1)


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


vq = load("vanilla_quine", os.path.join(ROOT, "vanilla", "quine.py"))
eq = load("experiments_quine", os.path.join(ROOT, "vanilla-experiments", "quine.py"))
ex = load("experiment", os.path.join(ROOT, "replicate-other", "experiment.py"))


def b64(t):
    return base64.b64encode(t.detach().cpu().numpy().astype(np.float32).tobytes()).decode()


def paper_net(init="he_uniform", proj_std=0.1):
    torch.manual_seed(0)
    return vq.VanillaQuine(init=init, proj_std=proj_std)


fix = {}

# starting weights, projection and the first shuffle
m = paper_net()
fix["theta"] = b64(m.theta)
fix["proj_rows"] = {str(r): m.proj[r].tolist() for r in [0, 1, 12345, 20099]}
order = torch.randperm(m.n)
fix["order"] = order[:30].tolist()
fix["metrics"] = m.metrics()

# loss and gradient on the first minibatch, without and with the KL term
idx = order[:10]
target = m.theta.detach().clone()
for beta in [0.0, 0.5]:
    m.theta.grad = None
    pred = m(idx)
    loss = (pred - target[idx]).pow(2).sum()
    if beta:
        mu_f, std_f = pred.mean(), pred.std() + 1e-8
        mu_t, std_t = target.mean(), target.std()
        loss = loss + beta * (torch.log(std_t / std_f) + (std_f ** 2 + (mu_f - mu_t) ** 2) / (2 * std_t ** 2) - 0.5)
    loss.backward()
    fix[f"loss_beta{beta:g}"] = loss.item()
    fix[f"grad_beta{beta:g}"] = b64(m.theta.grad)
fix["pred_batch"] = m(idx).tolist()

# three optimizer steps for each optimizer, on the first three minibatches
optimizers = {
    "sgd": lambda p: torch.optim.SGD(p, lr=0.01),
    "momentum": lambda p: torch.optim.SGD(p, lr=0.01, momentum=0.9),
    "adam": lambda p: torch.optim.Adam(p),
    "adagrad": lambda p: torch.optim.Adagrad(p),
    "adamax": lambda p: torch.optim.Adamax(p),
    "rmsprop": lambda p: torch.optim.RMSprop(p),
}
fix["steps"] = {}
for name, make in optimizers.items():
    m = paper_net()
    opt = make(m.parameters())
    target = m.theta.detach().clone()
    grads = []
    for k in range(3):
        idx = order[k * 10:(k + 1) * 10]
        loss = (m(idx) - target[idx]).pow(2).sum()
        opt.zero_grad()
        loss.backward()
        grads.append(b64(m.theta.grad))
        opt.step()
    fix["steps"][name] = {"theta": b64(m.theta), "grads": grads}

# other starts
fix["lecun_theta"] = b64(paper_net("lecun").theta)
fix["he_theta"] = b64(paper_net("he").theta)
fix["proj1_row0"] = paper_net(proj_std=1.0).proj[0].tolist()

# the noise of the first hill-climbing step
m = paper_net()
torch.randperm(m.n)
noise = torch.randn_like(m.theta)
fix["hill_noise"] = b64(noise)

# one-layer quines
fix["linear"] = {}
for n in [10, 30, 100]:
    torch.manual_seed(0)
    probe = eq.VanillaQuine(proj_dim=n, layers=1)
    raw = probe.proj / 0.1
    alpha = eq.exact_quine_alpha(raw)
    torch.manual_seed(0)
    lq = eq.VanillaQuine(proj_dim=n, layers=1, proj_std=alpha)
    order = torch.randperm(n)
    idx = order[:10]
    w = lq.theta
    rel = (lq(idx) - w[idx]).pow(2).sum() / w.pow(2).sum()
    rel.backward()
    fix["linear"][str(n)] = {
        "raw": b64(raw), "w": b64(w), "alpha": alpha, "order": order.tolist(),
        "rel_loss": rel.item(), "rel_grad": b64(w.grad),
    }

# network B and its accuracy on the test digits
train_x, train_y, test_x, test_y = ex.load_mnist()
torch.manual_seed(0)
b = ex.SmallMLP()
ex.train_b(b, train_x, train_y)
vector = torch.nn.utils.parameters_to_vector(b.parameters()).detach()
with torch.no_grad():
    logits = b(test_x[:5])
fix["b_vector"] = b64(vector)
fix["b_logits"] = logits.tolist()
fix["b_accuracy"] = ex.test_accuracy(b, test_x, test_y)

with open(os.path.join(HERE, "fixtures.json"), "w") as f:
    json.dump(fix, f)
print("saved", os.path.join(HERE, "fixtures.json"))
