# The MNIST accuracy of each generation of the auxiliary quine, as a picture for the README.
# The numbers are from our notebook run (Fix_NN_Quine.ipynb), the same ones as in our report.
#   python plot_generations.py
import os

import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))

with_fix = [89.7, 75.3, 61.5, 41.1, 37.4, 38.5, 9.0]  # generations 0 to 6
paper = [90.8, 13.5, 11.9, 9.7, 10.0, 9.8]  # generations 0 to 5, generation 6 was not run

BLUE = "#257de0"
ORANGE = "#f47230"
INK = "#191919"
GRAY = "#666666"
LINE = "#c2c2c2"
GRID = "#e7e7e7"


def draw_line(ax, values, color, name):
    ax.plot(range(len(values)), values, color=color, linewidth=1.6, marker="o", markersize=6.5,
            markeredgecolor="white", markeredgewidth=1.4, label=name, zorder=3)


def main():
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.sans-serif"] = ["Segoe UI", "Helvetica Neue", "Arial", "DejaVu Sans"]
    fig, ax = plt.subplots(figsize=(9, 4.4))

    # our fix puts generations 1 to 5 in the training loss, but not generation 6
    ax.axvspan(0.5, 5.5, color="#f5f5f7", zorder=0)
    ax.text(3, 103, "in our fix's training loss", ha="center", color=GRAY, fontsize=9.5)
    ax.text(6, 103, "not in the loss", ha="center", color=GRAY, fontsize=9.5)

    ax.axhline(10, color=GRAY, linewidth=1, linestyle=(0, (4, 3)), zorder=1)
    ax.text(-0.3, 12.5, "chance (10%)", color=GRAY, fontsize=9.5)

    draw_line(ax, with_fix, BLUE, "With our fix")
    draw_line(ax, paper, ORANGE, "Trained like the paper")
    ax.text(2.2, 64, "With our fix", color=INK, fontsize=10)
    ax.text(2.2, 17, "Trained like the paper", color=INK, fontsize=10)

    # only the numbers the README talks about
    for x, y, text in [(1, 75.3, "75.3%"), (5, 38.5, "38.5%"), (1, 13.5, "13.5%"), (6, 9.0, "9.0%")]:
        ax.annotate(text, (x, y), xytext=(7, 6), textcoords="offset points", color=INK, fontsize=9.5)

    ax.set_xlim(-0.4, 6.6)
    ax.set_ylim(0, 108)
    ax.set_xticks(range(7))
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_yticklabels(["0%", "25%", "50%", "75%", "100%"])
    ax.set_xlabel("generation (0 is the trained network, 1 is its copy, 2 is the copy's copy, ...)",
                  color=GRAY, fontsize=10, labelpad=8)
    ax.set_title("MNIST test accuracy of each generation", loc="left", color=INK, fontsize=12.5,
                 fontweight="semibold", pad=14)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ["top", "right", "left"]:
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(LINE)
    ax.tick_params(length=0, labelcolor=GRAY, labelsize=9.5)
    ax.legend(loc="upper right", bbox_to_anchor=(1, 0.93), frameon=False, fontsize=9.5, labelcolor=INK)

    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "generations.png"), dpi=200, facecolor="white")
    print("saved generations.png")


if __name__ == "__main__":
    main()
