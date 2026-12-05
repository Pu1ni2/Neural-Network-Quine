import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(HERE, "results", "lr0.002")
FIGURES_DIR = os.path.join(HERE, "figures")

ROWS = ["a50", "a100", "a200", "frozen", "quine", "quine_rel"]
NAMES = {
    "a50": "A copies B (width 50)",
    "a100": "A copies B (width 100)",
    "a200": "A copies B (width 200)",
    "frozen": "(b) A copies its frozen start",
    "quine": "(a) quine, paper loss",
    "quine_rel": "(c) quine, relative loss",
}
COLORS = {"a50": "tab:cyan", "a100": "tab:blue", "a200": "tab:purple",
          "frozen": "tab:green", "quine": "tab:red", "quine_rel": "tab:orange"}

# B's layers, in the order they sit in the flat list
LAYERS = [("fc1.weight", 784 * 25), ("fc1.bias", 25), ("fc2.weight", 25 * 10), ("fc2.bias", 10)]
LAYER_COLORS = ["tab:blue", "tab:orange", "tab:green", "tab:red"]


def load(name):
    # the same file from every seed folder
    results = []
    for folder in sorted(glob.glob(os.path.join(RESULTS_DIR, "seed*"))):
        path = os.path.join(folder, name + ".json")
        if os.path.exists(path):
            with open(path) as f:
                results.append(json.load(f))
    return results


def mean_std(values, digits=3):
    if len(values) == 1:
        return f"{values[0]:.{digits}f}"
    return f"{np.mean(values):.{digits}f} ± {np.std(values, ddof=1):.{digits}f}"


def make_table():
    b = load("b")
    lines = [
        f"B: {b[0]['params']:,} parameters, test accuracy {mean_std([r['accuracy'] for r in b])}, "
        f"all-zero B {mean_std([r['all_zero_accuracy'] for r in b])} ({len(b)} seeds, mean ± std)",
        "",
        "| Setup | Trainable weights | Copy error | Relative error | Correlation | Rebuilt accuracy "
        "| Target size, mean abs (start -> end) |",
        "|---|--:|--:|--:|--:|--:|--:|",
    ]
    for row in ROWS:
        runs = load(row)
        if not runs:
            continue
        final = [r["final"] for r in runs]
        accuracy = "not applicable"
        if "rebuilt_accuracy" in runs[0]:
            accuracy = mean_std([r["rebuilt_accuracy"] for r in runs])
        start = np.mean([r["history"][0]["mean_abs_target"] for r in runs])
        end = np.mean([f["mean_abs_target"] for f in final])
        lines.append(
            f"| {NAMES[row]} | {runs[0]['trainable_weights']:,} "
            f"| {mean_std([f['copy_error'] for f in final], 1)} "
            f"| {mean_std([f['relative_error'] for f in final])} "
            f"| {mean_std([f['corr'] for f in final])} "
            f"| {accuracy} | {start:.4f} -> {end:.4f} |"
        )
    table = "\n".join(lines)
    print(table)
    with open(os.path.join(HERE, "table.md"), "w", encoding="utf-8") as f:
        f.write(table + "\n")


def plot_training():
    plt.figure(figsize=(7.5, 4.5))
    for row in ROWS:
        runs = load(row)
        if not runs:
            continue
        epochs = [h["epoch"] for h in runs[0]["history"]]
        errors = np.mean([[h["relative_error"] for h in r["history"]] for r in runs], axis=0)
        plt.plot(epochs, errors, label=NAMES[row], color=COLORS[row])
    plt.axhline(1, color="gray", linestyle="--", linewidth=1)
    plt.yscale("log")
    plt.xlabel("epoch")
    plt.ylabel("relative error (1 = same as predicting 0)")
    plt.title("Relative error during training (mean of seeds)")
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, "training.png"), dpi=130)
    plt.close()


def plot_scatter(seed=0):
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.5))
    for ax, row in zip(axes, ["a50", "a100", "a200"]):
        path = os.path.join(RESULTS_DIR, f"seed{seed}", row + ".pt")
        if not os.path.exists(path):
            continue
        data = torch.load(path)
        pred = data["pred"].numpy()
        target = data["target"].numpy()
        start = 0
        for (name, size), color in zip(LAYERS, LAYER_COLORS):
            ax.scatter(target[start:start + size], pred[start:start + size], s=3, alpha=0.4,
                       color=color, label=name)
            start += size
        lim = max(abs(target).max(), abs(pred).max())
        ax.plot([-lim, lim], [-lim, lim], color="gray", linewidth=1)  # a perfect copy sits on this line
        ax.set_title(NAMES[row])
        ax.set_xlabel("B's real value")
    axes[0].set_ylabel("A's prediction")
    axes[0].legend(markerscale=4, fontsize=8)
    fig.suptitle(f"Real values vs. A's predictions (seed {seed})")
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURES_DIR, "scatter.png"), dpi=130)
    plt.close(fig)


def plot_noise():
    noise = load("noise")
    b = load("b")
    levels = [p["level"] for p in noise[0]]
    accuracy = np.mean([[p["accuracy"] for p in run] for run in noise], axis=0)
    corr = np.mean([[p["corr"] for p in run] for run in noise], axis=0)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
    axes[0].plot(levels, accuracy, "o-", color="gray", label="B + random noise")
    axes[1].plot(corr, accuracy, "o-", color="gray", label="B + random noise")
    for row in ["a50", "a100", "a200"]:
        runs = load(row)
        if not runs:
            continue
        rebuilt = [r["rebuilt_accuracy"] for r in runs]
        axes[0].scatter([r["final"]["relative_error"] for r in runs], rebuilt, color=COLORS[row],
                        label=NAMES[row], zorder=3)
        axes[1].scatter([r["final"]["corr"] for r in runs], rebuilt, color=COLORS[row],
                        label=NAMES[row], zorder=3)
    for ax in axes:
        ax.axhline(np.mean([r["accuracy"] for r in b]), color="black", linestyle=":", linewidth=1,
                   label="original B")
        ax.axhline(np.mean([r["all_zero_accuracy"] for r in b]), color="red", linestyle=":", linewidth=1,
                   label="all-zero B")
    axes[0].set_xscale("log")
    axes[0].set_xlabel("relative error")
    axes[0].set_ylabel("test accuracy of the rebuilt B")
    axes[1].set_xlabel("correlation with B")
    axes[1].legend(fontsize=8)
    fig.suptitle("How good does a copy have to be? (each dot is one seed)")
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURES_DIR, "noise.png"), dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    os.makedirs(FIGURES_DIR, exist_ok=True)
    make_table()
    plot_training()
    plot_scatter()
    plot_noise()
    print("saved table.md and figures/")
