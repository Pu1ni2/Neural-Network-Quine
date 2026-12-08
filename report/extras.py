import os
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_rgba
from matplotlib.patches import FancyBboxPatch, Rectangle

# numbers and the diagram for our part of the report

HERE = os.path.dirname(os.path.abspath(__file__))
FIGS_DIR = os.path.join(HERE, "figs")
RESULT_FIGURES = os.path.join(HERE, "..", "replicate-other", "figures")

# the two SELU constants
LAMBDA = 1.0507009873554805
SELU_ALPHA = 1.6732632423543772

# same colors as replicate-other/plots.py, gray for the parts that are not trained
GRAY = "#888888"
BLUE = "#257de0"
PINK = "#ee7fac"
ORANGE = "#f47230"
YELLOW = "#f2a600"
TEXT = "#222222"


def selu(x):
    return LAMBDA * np.where(x > 0, x, SELU_ALPHA * (np.exp(x) - 1))


def projection_numbers(n=20100, d=100, std=0.1, pairs=100000):
    # the paper's quine: 20,100 weights, and each one gets a row of 100 random numbers
    rng = np.random.default_rng(0)
    table = rng.normal(0, std, size=(n, d))
    i = rng.integers(0, n, pairs)
    j = rng.integers(0, n, pairs)
    keep = i != j
    i = i[keep]
    j = j[keep]

    lengths = np.linalg.norm(table, axis=1)
    distances = np.linalg.norm(table[i] - table[j], axis=1)
    cosines = (table[i] * table[j]).sum(axis=1) / (lengths[i] * lengths[j])
    print("random projection of the paper's quine")
    print(f"  P has {n:,} x {d} = {n * d:,} fixed numbers, for {n:,} weights")
    print(f"  length of a row          {lengths.mean():.3f} +- {lengths.std():.3f}   (one-hot vectors: 1)")
    print(f"  distance between 2 rows  {distances.mean():.3f} +- {distances.std():.3f}   (one-hot vectors: {np.sqrt(2):.3f})")
    print(f"  cosine between 2 rows   {cosines.mean():+.3f} +- {cosines.std():.3f}   (one-hot vectors: 0)")
    print(f"  pairs with |cosine| < 0.2: {np.mean(np.abs(cosines) < 0.2):.1%}")


def relative_error(S, w):
    return np.sum((S @ w - w) ** 2) / np.sum(w ** 2)


def two_weight_example():
    # a one-layer quine with 2 weights: f = S w with S = SELU(alpha P0)
    P0 = np.array([[1.0, 0.5], [0.5, 1.0]])
    print("two-weight example, P0 =", P0.tolist())
    print("  eigenvalues of P0:", np.linalg.eigvalsh(P0).tolist())

    alpha = 1 / (1.5 * LAMBDA)
    S = selu(alpha * P0)
    print(f"  alpha = 1 / (1.5 lambda) = {alpha:.4f}   det(S - I) = {np.linalg.det(S - np.eye(2)):.1e}")
    for w in [[1, 1], [2, 2], [0.001, 0.001], [0, 0], [1, -1]]:
        w = np.array(w, dtype=float)
        line = f"  w = {w.tolist()}  ->  S w = {np.round(S @ w, 4).tolist()}"
        if w.any():
            line += f"   relative error {relative_error(S, w):.4f}"
        print(line)

    S = selu(0.1 * P0)
    best = np.linalg.svd(S - np.eye(2), compute_uv=False).min() ** 2
    print(f"  alpha = 0.1: eigenvalues of S {np.round(np.linalg.eigvalsh(S), 4).tolist()}")
    print(f"  best relative error for any non-zero w: {best:.4f}   (predicting 0 gives 1)")


def box(ax, x, y, width, height, text, color, fontsize=11):
    ax.add_patch(FancyBboxPatch((x - width / 2, y - height / 2), width, height,
                                boxstyle="round,pad=0,rounding_size=0.08",
                                facecolor=to_rgba(color, 0.18), edgecolor=color, linewidth=1.3))
    ax.text(x, y, text, ha="center", va="center", fontsize=fontsize, color=TEXT, linespacing=1.35)


def arrow(ax, start, end, dashed=False):
    ax.annotate("", xy=end, xytext=start,
                arrowprops=dict(arrowstyle="-|>", color="#555555", lw=1.3, mutation_scale=13,
                                linestyle="--" if dashed else "-", shrinkA=0, shrinkB=0))


def cells(ax, x, y, columns, rows, highlight_row=None, highlight_column=None, labels=None):
    # a small grid of squares, with one row or one column colored in
    size = 0.26
    for r in range(rows):
        for c in range(columns):
            color = to_rgba(GRAY, 0.12)
            if r == highlight_row or c == highlight_column:
                color = to_rgba(YELLOW, 0.55)
            ax.add_patch(Rectangle((x + c * size, y - (r + 1) * size), size, size,
                                   facecolor=color, edgecolor=GRAY, linewidth=0.8))
            if labels is not None:
                ax.text(x + (c + 0.5) * size, y - (r + 0.5) * size, labels[c],
                        ha="center", va="center", fontsize=9, color=TEXT)


def draw_diagram():
    fig = plt.figure(figsize=(10, 4.3))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 4.3)
    ax.axis("off")

    # top row: the network, the same for the quine and the copier
    top = 3.6
    boxes = [(0.8, 1.3, "position $c$\nof one weight", GRAY),
             (2.38, 1.2, "one-hot $e_c$\n($n$ numbers)", GRAY),
             (4.26, 1.9, "fixed random $P$\n($n \\times d$, not trained)", GRAY),
             (6.24, 1.4, "address $P^\\top e_c$\n(row $c$ of $P$)", GRAY),
             (7.845, 1.15, "SELU layers\n(trained)", BLUE),
             (9.275, 1.05, "prediction\n$f(c)$", BLUE)]
    for x, width, text, color in boxes:
        box(ax, x, top, width, 0.8, text, color)
    for (x1, w1, _, _), (x2, w2, _, _) in zip(boxes[:-1], boxes[1:]):
        arrow(ax, (x1 + w1 / 2, top), (x2 - w2 / 2, top))
    ax.text(4.26, 2.97, "2,010,000 numbers in the paper,\nnot part of the copy",
            ha="center", va="center", fontsize=9, color="#666666")

    # bottom left: a small example of why the one-hot vector just picks row c of P
    ax.text(0.15, 2.4, "Example with $n = 6$ weights and $d = 4$, for $c = 3$:",
            ha="left", va="center", fontsize=10.5, color=TEXT)
    row_top = 1.73
    cells(ax, 0.3, row_top, 6, 1, highlight_column=2, labels=["0", "0", "1", "0", "0", "0"])
    ax.text(2.13, row_top - 0.13, "$\\times$", ha="center", va="center", fontsize=14, color=TEXT)
    cells(ax, 2.45, row_top + 2 * 0.26, 4, 6, highlight_row=2)
    ax.text(3.8, row_top - 0.13, "$=$", ha="center", va="center", fontsize=14, color=TEXT)
    cells(ax, 4.1, row_top, 4, 1, highlight_row=0)
    ax.text(1.08, 1.22, "$e_3$ (one-hot)", ha="center", va="center", fontsize=10, color=TEXT)
    ax.text(2.97, 0.42, "$P$ (fixed, random)", ha="center", va="center", fontsize=10, color=TEXT)
    ax.text(4.62, 1.22, "row 3 of $P$", ha="center", va="center", fontsize=10, color=TEXT)

    # bottom right: what the prediction is compared with
    box(ax, 6.85, 1.85, 1.9, 0.95, "$\\mathbf{Quine}$\ntarget $w_c$ = weight $c$\nof its own SELU layers", PINK, 10.5)
    box(ax, 8.95, 1.85, 1.9, 0.95, "$\\mathbf{Copying\\ B}$\ntarget $b_c$ = weight $c$\nof network B (frozen)", ORANGE, 10.5)
    box(ax, 8.95, 0.55, 1.9, 0.75, "after training: all\npredictions go into a\nfresh B, tested on MNIST", ORANGE, 10)
    arrow(ax, (9.05, top - 0.4), (7.45, 1.85 + 0.475))
    arrow(ax, (9.3, top - 0.4), (9.1, 1.85 + 0.475))
    arrow(ax, (7.65, top - 0.4), (6.95, 1.85 + 0.475), dashed=True)
    arrow(ax, (8.95, 1.85 - 0.475), (8.95, 0.55 + 0.375))
    ax.text(7.0, 2.75, "its own\nweights", ha="right", va="center", fontsize=9, color="#666666")
    ax.text(8.65, 2.6, "should\nequal", ha="center", va="center", fontsize=9, color="#666666")

    os.makedirs(FIGS_DIR, exist_ok=True)
    fig.savefig(os.path.join(FIGS_DIR, "quine_diagram.png"), dpi=200)
    plt.close(fig)


def copy_figures():
    # the two result figures are made by replicate-other/plots.py
    os.makedirs(FIGS_DIR, exist_ok=True)
    for name in ["before_after.png", "learning_rate.png"]:
        shutil.copy(os.path.join(RESULT_FIGURES, name), os.path.join(FIGS_DIR, name))


if __name__ == "__main__":
    projection_numbers()
    print()
    two_weight_example()
    draw_diagram()
    copy_figures()
