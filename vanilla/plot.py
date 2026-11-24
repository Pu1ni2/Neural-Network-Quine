import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from matplotlib.colors import LinearSegmentedColormap

from quine import VanillaQuine

SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]
DIVERGING = LinearSegmentedColormap.from_list("div", ["#2a78d6", "#e4e3df", "#eb6834"])

plt.rcParams.update({
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": "#e4e3df", "grid.linewidth": 0.8, "axes.edgecolor": "#8a897f",
    "axes.labelcolor": "#3d3c36", "xtick.color": "#5c5b53", "ytick.color": "#5c5b53",
    "lines.linewidth": 2, "legend.frameon": False, "figure.dpi": 130,
})


def load(out, name):
    h = json.loads((out / f"{name}.json").read_text())
    return [r["epoch"] for r in h], h


def line_chart(out, runs, path, title, key="loss", xlabel="epoch", ylabel="self-replicating loss", log=True):
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for (name, label), color in zip(runs, SERIES):
        if not (out / f"{name}.json").exists():
            continue
        x, h = load(out, name)
        ax.plot(x, [r[key] for r in h], color=color, label=label)
    if log:
        ax.set_yscale("log")
    ax.set(title=title, xlabel=xlabel, ylabel=ylabel)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / path)
    plt.close(fig)


def weight_maps(out, name, path):
    model = VanillaQuine()
    model.load_state_dict(torch.load(out / f"{name}.pt", map_location="cpu"))
    with torch.no_grad():
        pred = model.predict_all()
    w, p = model.weights(model.theta.detach()), model.weights(pred)
    fig, axes = plt.subplots(2, 2, figsize=(8, 8))
    for row, (title, mats) in enumerate([("weights", w), ("predictions", p)]):
        for col in range(2):
            m = mats[col]
            scale = w[col].abs().max().item()
            ax = axes[row, col]
            im = ax.imshow(m, cmap=DIVERGING, vmin=-scale, vmax=scale)
            ax.set_title(f"layer {col + 1} {title}")
            ax.grid(False)
            ax.set_xticks([])
            ax.set_yticks([])
            fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(out / path)
    plt.close(fig)


def beta_sweep(out, path, betas=("0", "0.001", "0.01", "0.1", "1", "10")):
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5), sharex="row")
    for row, (base, xlabel) in enumerate([("adamax_long", "epoch"), ("regen_T1", "generation")]):
        for beta, color in zip(betas, SERIES):
            name = base if beta == "0" else f"{base}_beta{beta}"
            if not (out / f"{name}.json").exists():
                continue
            x, h = load(out, name)
            for col, key in enumerate(["rel_loss", "corr"]):
                axes[row, col].plot(x, [r.get(key, float("nan")) for r in h], color=color, label=f"β = {beta}")
        axes[row, 0].axhline(1.0, color="#8a897f", linewidth=1, linestyle="--")
        axes[row, 0].set(title=f"{base}: relative loss (1 = predicting 0)", xlabel=xlabel,
                         ylabel="‖f − θ‖² / ‖θ‖²", yscale="log")
        axes[row, 1].set(title=f"{base}: corr(f, θ)", xlabel=xlabel, ylabel="Pearson r")
    axes[0, 1].legend()
    fig.tight_layout()
    fig.savefig(out / path)
    plt.close(fig)


def main():
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "results")
    names = ["sgd", "momentum", "adam", "adagrad", "adamax", "rmsprop"]
    line_chart(out, [(f"opt_{n}", n) for n in names], "fig4_optimizers.png",
               "Gradient-based optimizers on a vanilla quine")
    line_chart(out, [("adamax_long", "adamax")], "adamax_long.png", "Adamax, 100 epochs")
    line_chart(out, [("hill_scratch", "from init"), ("hill_from_sgd", "from SGD (30 ep)"),
                     ("hill_from_adamax", "from Adamax (30 ep)")],
               "fig5_hill_climbing.png", "Hill-climbing a vanilla quine")
    regen = [("regen_T1", "T = 1 (Adamax)"), ("regen_T0", "T = 0")]
    line_chart(out, regen, "fig6_regeneration.png", "Regeneration", xlabel="generation")
    line_chart(out, regen, "fig6_regeneration_weights.png", "Regeneration: weight magnitude",
               key="mean_abs_w", xlabel="generation", ylabel="mean |w|")
    beta_sweep(out, "beta_sweep.png")
    if (out / "regen_T1.pt").exists():
        weight_maps(out, "regen_T1", "fig7_regen_weights.png")


if __name__ == "__main__":
    main()
