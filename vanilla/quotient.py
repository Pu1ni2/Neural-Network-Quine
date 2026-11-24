import argparse
import math
from pathlib import Path

import torch

from quine import VanillaQuine


def evaluate(model):
    m = model.metrics()
    return m if all(math.isfinite(v) for v in m.values()) else None


def main():
    p = argparse.ArgumentParser(description="Self-replicating quotient of saved quines vs. untrained networks")
    p.add_argument("--out", default="results")
    p.add_argument("--random-seeds", type=int, default=20)
    args = p.parse_args()

    rows = []
    for path in sorted(Path(args.out).glob("*.pt")):
        model = VanillaQuine()
        model.load_state_dict(torch.load(path, map_location="cpu"))
        rows.append((path.stem, evaluate(model)))

    rand = []
    for seed in range(args.random_seeds):
        torch.manual_seed(seed)
        rand.append(VanillaQuine().metrics())
    q = torch.tensor([r["quotient"] for r in rand])
    print(f"untrained networks ({args.random_seeds} seeds): Q = {q.mean():.3f} ± {q.std():.3f}, "
          f"max {q.max():.3f}\n")

    print(f"{'run':24s} {'loss':>10s} {'Q':>7s} {'Q if 0':>7s} {'Q - Q0':>7s} {'corr':>7s} {'rms':>8s}")
    for name, m in sorted(rows, key=lambda r: -r[1]["quotient"] if r[1] else math.inf):
        if m is None:
            print(f"{name:24s} {'diverged':>10s}")
            continue
        print(f"{name:24s} {m['loss']:10.4f} {m['quotient']:7.3f} {m['quotient_zero']:7.3f} "
              f"{m['quotient'] - m['quotient_zero']:+7.3f} {m['corr']:+7.3f} {m['rms_margin']:8.5f}")


if __name__ == "__main__":
    main()
