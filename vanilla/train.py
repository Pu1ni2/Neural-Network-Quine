import argparse
import json
import time
from pathlib import Path

import torch

from quine import VanillaQuine

OPTIMIZERS = {
    "sgd": lambda p: torch.optim.SGD(p, lr=0.01),
    "momentum": lambda p: torch.optim.SGD(p, lr=0.01, momentum=0.9),
    "adam": lambda p: torch.optim.Adam(p),
    "adagrad": lambda p: torch.optim.Adagrad(p),
    "adamax": lambda p: torch.optim.Adamax(p),
    "rmsprop": lambda p: torch.optim.RMSprop(p),
}


def make_model(args):
    torch.manual_seed(args.seed)
    return VanillaQuine(init=args.init, proj_std=args.proj_std).to(args.device)


def gaussian_kl(pred, mu_t, std_t, eps=1e-8):
    """KL(N(mu_f, std_f^2) || N(mu_t, std_t^2)) of the minibatch predictions vs. all target weights."""
    mu_f, std_f = pred.mean(), pred.std() + eps
    return torch.log(std_t / std_f) + (std_f.pow(2) + (mu_f - mu_t).pow(2)) / (2 * std_t.pow(2)) - 0.5


def batch_loss(model, idx, target, beta, theta=None):
    pred = model(idx, theta)
    loss = (pred - target[idx]).pow(2).sum()
    if beta:
        loss = loss + beta * gaussian_kl(pred, target.mean(), target.std())
    return loss


def opt_epoch(model, opt, batch_size, beta=0.0):
    target = model.theta.detach().clone()
    for idx in torch.randperm(model.n, device=target.device).split(batch_size):
        loss = batch_loss(model, idx, target, beta)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()


@torch.no_grad()
def hill_epoch(model, batch_size, sigma, beta=0.0):
    theta = model.theta
    target = theta.clone()
    for idx in torch.randperm(model.n, device=theta.device).split(batch_size):
        cand = theta + sigma * torch.randn_like(theta)
        old = batch_loss(model, idx, target, beta, theta)
        new = batch_loss(model, idx, target, beta, cand)
        theta.copy_(torch.where(new < old, cand, theta))


def log(history, tag, epoch, model, t0):
    m = model.metrics()
    history.append({"epoch": epoch, **m})
    print(f"[{tag}] epoch {epoch:5d}  loss {m['loss']:10.4f}  Q {m['quotient']:6.3f}  "
          f"rel {m['rel_loss']:.4f}  corr {m['corr']:+.4f}  "
          f"margin {m['margin']:.5f}  "
          f"mean|w| {m['mean_abs_w']:.5f}  {time.time() - t0:6.1f}s", flush=True)
    return m


def run_optimizer(name, epochs, args, model=None):
    model = model or make_model(args)
    opt = OPTIMIZERS[name](model.parameters())
    history, t0 = [], time.time()
    log(history, name, 0, model, t0)
    for e in range(1, epochs + 1):
        opt_epoch(model, opt, args.batch_size, args.beta)
        if not torch.isfinite(model.theta).all():
            print(f"[{name}] diverged at epoch {e}")
            break
        log(history, name, e, model, t0)
    return model, history


def run_hill(epochs, args, model=None, tag="hill"):
    model = model or make_model(args)
    history, t0 = [], time.time()
    log(history, tag, 0, model, t0)
    for e in range(1, epochs + 1):
        hill_epoch(model, args.batch_size, args.sigma, args.beta)
        if e % args.log_every == 0 or e == epochs:
            log(history, tag, e, model, t0)
    return model, history


def run_regeneration(generations, opt_epochs, args):
    model = make_model(args)
    opt = torch.optim.Adamax(model.parameters())
    tag = f"regen_T{opt_epochs}"
    history, t0 = [], time.time()
    log(history, tag, 0, model, t0)
    for g in range(1, generations + 1):
        for _ in range(opt_epochs):
            opt_epoch(model, opt, args.batch_size, args.beta)
        model.regenerate()
        log(history, tag, g, model, t0)
    return model, history


def main():
    p = argparse.ArgumentParser()
    p.add_argument("experiments", nargs="*", default=["optimizers", "adamax", "hill", "regen"])
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--adamax-epochs", type=int, default=100)
    p.add_argument("--hill-epochs", type=int, default=1000)
    p.add_argument("--generations", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=10)
    p.add_argument("--sigma", type=float, default=3e-5)
    p.add_argument("--log-every", type=int, default=10)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="results")
    p.add_argument("--beta", type=float, default=0.0,
                   help="weight of the Gaussian KL between prediction and weight distributions")
    p.add_argument("--init", default="he_uniform", choices=["he_uniform", "he", "lecun"])
    p.add_argument("--proj-std", type=float, default=0.1, help="std of the fixed random projection")
    p.add_argument("--threads", type=int, default=1, help="torch CPU threads")
    p.add_argument("--save-weights", action="store_true", help="save trained model state_dicts as .pt")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    out = Path(args.out)
    out.mkdir(exist_ok=True)
    torch.set_num_threads(args.threads)
    print(f"device: {args.device}")

    suffix = f"_beta{args.beta:g}" if args.beta else ""
    if args.init != "he_uniform" or args.proj_std != 0.1:
        suffix += f"_{args.init}_proj{args.proj_std:g}"

    def save(name, model, history):
        name += suffix
        (out / f"{name}.json").write_text(json.dumps(history))
        if args.save_weights:
            torch.save(model.state_dict(), out / f"{name}.pt")

    if "optimizers" in args.experiments:
        for name in OPTIMIZERS:
            save(f"opt_{name}", *run_optimizer(name, args.epochs, args))

    if "adamax" in args.experiments:
        save("adamax_long", *run_optimizer("adamax", args.adamax_epochs, args))

    if "hill" in args.experiments:
        save("hill_scratch", *run_hill(args.hill_epochs, args))
        sgd, _ = run_optimizer("sgd", args.epochs, args)
        save("hill_from_sgd", *run_hill(args.hill_epochs // 10, args, sgd, "hill_from_sgd"))
        adamax, _ = run_optimizer("adamax", args.epochs, args)
        save("hill_from_adamax", *run_hill(args.hill_epochs // 10, args, adamax, "hill_from_adamax"))

    if "regen" in args.experiments:
        save("regen_T1", *run_regeneration(args.generations, 1, args))
        if not args.beta:
            save("regen_T0", *run_regeneration(args.generations, 0, args))


if __name__ == "__main__":
    main()
