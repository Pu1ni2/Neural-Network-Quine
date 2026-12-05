import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(HERE, "results")
FIGURES_DIR = os.path.join(HERE, "figures")

LEARNING_RATES = [0.002, 0.001, 0.0005, 0.0002]
ROWS = ["a50", "a100", "a200", "frozen", "quine", "quine_rel"]
WIDTHS = ["a50", "a100", "a200"]
NAMES = {
    "a50": "A copies B (width 50)",
    "a100": "A copies B (width 100)",
    "a200": "A copies B (width 200)",
    "frozen": "(b) A copies its frozen start",
    "quine": "(a) quine, paper loss",
    "quine_rel": "(c) quine, relative loss",
}
# colors checked so that colorblind readers can tell them apart
COLORS = {"a50": "#257de0", "a100": "#f47230", "a200": "#00b894",
          "frozen": "#f2a600", "quine": "#ee7fac", "quine_rel": "#008a17"}

# B's two layers, in the order they sit in the flat list (each one is weights then biases)
LAYERS = [("layer 1 (784 -> 25)", 784 * 25 + 25), ("layer 2 (25 -> 10)", 25 * 10 + 10)]
LAYER_COLORS = ["#6a4ce2", "#ec4647"]


def load(folder, name):
    # the same file from every seed, inside one results folder like results/lr0.002
    results = []
    for seed_folder in sorted(glob.glob(os.path.join(RESULTS_DIR, folder, "seed*"))):
        path = os.path.join(seed_folder, name + ".json")
        if os.path.exists(path):
            with open(path) as f:
                results.append(json.load(f))
    return results


def mean_std(values, digits=3):
    if len(values) == 1:
        return f"{values[0]:.{digits}f}"
    return f"{np.mean(values):.{digits}f} ± {np.std(values, ddof=1):.{digits}f}"


def make_table(folder):
    b = load(folder, "b")
    lines = [
        f"B: {b[0]['params']:,} parameters, test accuracy {mean_std([r['accuracy'] for r in b])}, "
        f"all-zero B {mean_std([r['all_zero_accuracy'] for r in b])} ({len(b)} seeds, mean ± std)",
        "",
        "| Setup | Trainable weights | Copy error | Relative error | Correlation | Rebuilt accuracy "
        "| Target size, mean abs (start -> end) |",
        "|---|--:|--:|--:|--:|--:|--:|",
    ]
    for row in ROWS:
        runs = load(folder, row)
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
    print("\n" + folder)
    print(table)
    with open(os.path.join(RESULTS_DIR, folder, "table.md"), "w", encoding="utf-8") as f:
        f.write(table + "\n")


def plot_training(folder):
    plt.figure(figsize=(7.5, 4.5))
    for row in ROWS:
        runs = load(folder, row)
        if not runs:
            continue
        epochs = [h["epoch"] for h in runs[0]["history"]]
        errors = np.mean([[h["relative_error"] for h in r["history"]] for r in runs], axis=0)
        plt.plot(epochs, errors, label=NAMES[row], color=COLORS[row])
    plt.axhline(1, color="gray", linestyle="--", linewidth=1)
    plt.yscale("log")
    plt.xlabel("epoch")
    plt.ylabel("relative error (1 = same as predicting 0)")
    plt.title(f"Relative error during training, {folder} (mean of seeds)")
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, folder, "training.png"), dpi=130)
    plt.close()


def draw_scatter(ax, folder, row, seed):
    # B's real values against A's predictions, one color per layer of B
    data = torch.load(os.path.join(RESULTS_DIR, folder, f"seed{seed}", row + ".pt"))
    pred = data["pred"].numpy()
    target = data["target"].numpy()
    start = 0
    for (name, size), color in zip(LAYERS, LAYER_COLORS):
        ax.scatter(target[start:start + size], pred[start:start + size], s=3, alpha=0.4,
                   color=color, label=name)
        start += size
    lim = max(abs(target).max(), abs(pred).max())
    ax.plot([-lim, lim], [-lim, lim], color="gray", linewidth=1)  # a perfect copy sits on this line
    ax.set_xlabel("B's real value")


def plot_scatter(folder, seed=0):
    # one panel for every width that was run in this folder
    rows = []
    for row in WIDTHS:
        if os.path.exists(os.path.join(RESULTS_DIR, folder, f"seed{seed}", row + ".pt")):
            rows.append(row)
    if not rows:
        return
    # squeeze=False keeps axes as a grid even when there is only one panel
    fig, axes = plt.subplots(1, len(rows), figsize=(max(6, 4.4 * len(rows)), 4.5), squeeze=False)
    axes = axes[0]
    for ax, row in zip(axes, rows):
        draw_scatter(ax, folder, row, seed)
        ax.set_title(NAMES[row])
    axes[0].set_ylabel("A's prediction")
    axes[0].legend(markerscale=4, fontsize=8)
    fig.suptitle(f"Real values vs. A's predictions ({folder}, seed {seed})")
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURES_DIR, folder, "scatter.png"), dpi=130)
    plt.close(fig)


def plot_noise(folder):
    widths = [row for row in WIDTHS if load(folder, row)]
    if not widths:
        return  # no copies of B in this folder
    noise = load(folder, "noise")
    b = load(folder, "b")
    levels = [p["level"] for p in noise[0]]
    accuracy = np.mean([[p["accuracy"] for p in run] for run in noise], axis=0)
    corr = np.mean([[p["corr"] for p in run] for run in noise], axis=0)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
    axes[0].plot(levels, accuracy, "o-", color="gray", label="B + random noise")
    axes[1].plot(corr, accuracy, "o-", color="gray", label="B + random noise")
    for row in widths:
        runs = load(folder, row)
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
    fig.suptitle(f"How good does a copy have to be? ({folder}, each dot is one seed)")
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURES_DIR, folder, "noise.png"), dpi=130)
    plt.close(fig)


def values_at(lr, row, key):
    # one number from every seed, after 100 epochs at this learning rate
    runs = load(f"lr{lr}", row)
    if key == "rebuilt_accuracy":
        return [r["rebuilt_accuracy"] for r in runs]
    return [r["final"][key] for r in runs]


def make_lr_table():
    # one small table per measure: setups down the side, learning rates across the top
    header = "| Setup | " + " | ".join(f"lr {lr}" for lr in LEARNING_RATES) + " |"
    line = "|---|" + "--:|" * len(LEARNING_RATES)
    lines = []
    for title, key, rows in [("Relative error", "relative_error", ROWS), ("Correlation", "corr", ROWS),
                             ("Rebuilt accuracy", "rebuilt_accuracy", WIDTHS)]:
        lines += [f"{title} after 100 epochs (mean ± std over seeds)", "", header, line]
        for row in rows:
            cells = [mean_std(values_at(lr, row, key)) for lr in LEARNING_RATES]
            lines.append(f"| {NAMES[row]} | " + " | ".join(cells) + " |")
        lines.append("")
    table = "\n".join(lines)
    print("\nlearning rates")
    print(table)
    with open(os.path.join(RESULTS_DIR, "learning_rates.md"), "w", encoding="utf-8") as f:
        f.write(table)


def plot_learning_rates():
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.5))
    for row in ROWS:
        means = [np.mean(values_at(lr, row, "relative_error")) for lr in LEARNING_RATES]
        stds = [np.std(values_at(lr, row, "relative_error"), ddof=1) for lr in LEARNING_RATES]
        axes[0].errorbar(LEARNING_RATES, means, yerr=stds, marker="o", capsize=3, color=COLORS[row],
                         label=NAMES[row])
    for row in WIDTHS:
        means = [np.mean(values_at(lr, row, "rebuilt_accuracy")) for lr in LEARNING_RATES]
        stds = [np.std(values_at(lr, row, "rebuilt_accuracy"), ddof=1) for lr in LEARNING_RATES]
        axes[1].errorbar(LEARNING_RATES, means, yerr=stds, marker="o", capsize=3, color=COLORS[row],
                         label=NAMES[row])
    b = load("lr0.002", "b")
    axes[0].axhline(1, color="gray", linestyle="--", linewidth=1)
    axes[1].axhline(np.mean([r["accuracy"] for r in b]), color="black", linestyle=":", linewidth=1,
                    label="original B")
    axes[1].axhline(np.mean([r["all_zero_accuracy"] for r in b]), color="red", linestyle=":", linewidth=1,
                    label="all-zero B")
    for ax in axes:
        ax.set_xscale("log")
        ax.set_xticks(LEARNING_RATES)
        ax.set_xticklabels([str(lr) for lr in LEARNING_RATES])
        ax.minorticks_off()
        ax.set_xlabel("learning rate (Adamax)")
        ax.legend(fontsize=8, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.15))  # under the plot, so no line is hidden
    axes[0].set_ylabel("relative error (1 = same as predicting 0)")
    axes[1].set_ylabel("test accuracy of the rebuilt B")
    fig.suptitle("Final results after 100 epochs for each learning rate (mean ± std over seeds)")
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURES_DIR, "learning_rate.png"), dpi=130)
    plt.close(fig)


def plot_before_after(seed=0):
    # the main result in one picture for the README: width 200 before and after the changes
    panels = [("lr0.002", "Before: the paper's settings"),
              ("lr0.0005_ep300", "After: smaller learning rate, 300 epochs")]
    for folder, title in panels:
        if not os.path.exists(os.path.join(RESULTS_DIR, folder, f"seed{seed}", "a200.pt")):
            return  # the .pt files are not in git, so the experiments have to be run first
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.8), sharex=True, sharey=True)
    for ax, (folder, title) in zip(axes, panels):
        draw_scatter(ax, folder, "a200", seed)
        accuracy = load(folder, "a200")[seed]["rebuilt_accuracy"]
        ax.set_title(f"{title}\nrebuilt B gets {100 * accuracy:.0f}%")
    original = load("lr0.002", "b")[seed]["accuracy"]
    axes[0].set_ylabel("A's prediction")
    axes[0].legend(markerscale=4, fontsize=8)
    fig.suptitle(f"A (width 200) copying B's weights, seed {seed} (the original B gets {100 * original:.0f}%)")
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURES_DIR, "before_after.png"), dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    # a table and figures for every results folder, then the learning rate comparison
    for folder in sorted(os.listdir(RESULTS_DIR)):
        if not os.path.isdir(os.path.join(RESULTS_DIR, folder)):
            continue
        os.makedirs(os.path.join(FIGURES_DIR, folder), exist_ok=True)
        make_table(folder)
        plot_training(folder)
        plot_scatter(folder)
        plot_noise(folder)
    make_lr_table()
    plot_learning_rates()
    plot_before_after()
    print("\nsaved the tables in results/ and the figures in figures/")
