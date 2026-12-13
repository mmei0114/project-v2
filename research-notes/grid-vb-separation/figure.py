"""Render an optional static figure from the verified summary (Matplotlib)."""

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
NAMES = {
    "original": "Original Period-3",
    "equal_trace": "Bands, original trace",
    "high_trace": "Bands, higher trace",
    "moderate": "Moderate separation",
    "strong": "Strong separation",
}


def render():
    with (ROOT / "summary.csv").open(encoding="utf8") as f:
        data = list(csv.DictReader(f))
    ink, teal, muted, accent = "#102C41", "#007C72", "#506A79", "#A34412"
    fig = plt.figure(figsize=(11, 5.3), facecolor="white")
    fig.text(
        0.036,
        0.905,
        "Test ARI across five four-class simulations",
        size=18,
        weight="bold",
        color=ink,
    )
    fig.text(
        0.036,
        0.839,
        "50 paired replications    /    400 training and 120 test subjects    /    50 binary observations per subject",
        size=10.5,
        color=muted,
    )
    ax = fig.add_axes([0.26, 0.22, 0.47, 0.52])
    ax.set_xlim(0.695, 1.013)
    ax.set_ylim(-0.55, 4.55)
    ax.set_xticks(
        np.arange(0.70, 1.01, 0.05), [f"{x:.2f}" for x in np.arange(0.70, 1.01, 0.05)]
    )
    ax.tick_params(
        axis="both", which="both", length=0, labelcolor=muted, labelsize=10, pad=6
    )
    ax.set_yticks([])
    ax.spines[:].set_visible(False)
    ax.grid(axis="x", color="#E1EAF0", lw=0.7)
    ax.axvline(0.90, color=accent, lw=1.3, ls=(0, (3, 3)))
    ax.text(0.90, 4.7, "0.90 target", ha="center", color=accent, fontsize=9)
    for x, label in [(0.036, "Scenario"), (0.80, "Mean ARI"), (0.925, "ARI > 0.90")]:
        fig.text(
            x,
            0.754,
            label,
            ha="left" if x < 0.5 else "center",
            size=10,
            color=muted,
            weight="bold",
        )
    for i, row in enumerate(data):
        y = len(data) - 1 - i
        yfig = 0.22 + 0.52 * (y + 0.55) / 5.10
        m = float(row["grid"])
        for x, label in [
            (0.036, NAMES[row["arm"]]),
            (0.80, f"{m:.4f}"),
            (0.925, f"{row['above_090']} / {row['n']}"),
        ]:
            fig.text(
                x,
                yfig,
                label,
                ha="left" if x < 0.5 else "center",
                va="center",
                size=11,
                color=ink,
                weight="bold" if y == 0 else "normal",
            )
        ax.plot(
            [float(row["lo"]), float(row["hi"])],
            [y, y],
            color=teal,
            lw=3,
            solid_capstyle="round",
        )
        ax.scatter(m, y, s=65, c=teal, edgecolors="white", zorder=4)
        ax.scatter(
            float(row["reference"]),
            y + 0.21,
            marker="D",
            s=28,
            facecolor="white",
            edgecolor=muted,
            zorder=3,
        )
    ax.plot(
        [],
        [],
        marker="o",
        lw=2.8,
        color=teal,
        label="Grid VB mean and 95% Monte Carlo interval",
    )
    ax.scatter(
        [],
        [],
        marker="D",
        facecolor="white",
        edgecolor=muted,
        label="Known-parameter mean (full rank)",
    )
    fig.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 0.038),
        ncol=2,
        frameon=False,
        fontsize=10,
        labelcolor=ink,
    )
    fig.savefig(ROOT / "comparison.png", dpi=175)
    plt.close(fig)


if __name__ == "__main__":
    render()
