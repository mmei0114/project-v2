"""Static diagnostic from verified Poisson run records."""

import csv
from pathlib import Path
from statistics import mean

import matplotlib.pyplot as plt
import numpy as np


def render():
    root = Path(__file__).resolve().parent
    rows = []
    for filename in ["poisson-scores.csv", "poisson-long.csv"]:
        with (root / filename).open(encoding="utf8") as f:
            rows.extend(r for r in csv.DictReader(f) if 331 <= int(r["rep"]) <= 360)
    ink, grey, teal, clay = "#153647", "#506C77", "#007367", "#B04F2C"
    fig = plt.figure(figsize=(11.6, 5.8), facecolor="white")
    fig.text(
        0.044,
        0.9,
        "Poisson VB   /   Test clustering and optimization stability",
        color=ink,
        weight="bold",
        size=17,
    )
    fig.text(
        0.044,
        0.842,
        "30 paired datasets per row    •    4 classes    •    400 training and 120 test subjects    •    50 visits",
        size=11,
        color=grey,
    )
    ax = fig.add_axes([0.315, 0.195, 0.452, 0.555])
    ax.set(xlim=(-0.055, 1.05), ylim=(-0.5, 5.5), yticks=[])
    ax.spines[:].set_visible(False)
    ax.set_xticks([0, 0.2, 0.4, 0.6, 0.8, 1])
    ax.tick_params(length=0, color=grey, labelcolor=grey)
    ax.axvline(0.9, ls=(0, (3, 3)), lw=1.4, color=clay, zorder=0)
    ax.text(0.9, 5.62, "0.90", color=clay, ha="center", size=10)
    ax.grid(axis="x", lw=0.7, color="#DCE5E9")
    ax.set_axisbelow(True)
    for x, title in [
        (0.044, "Design"),
        (0.155, "Start"),
        (0.25, "Steps"),
        (0.82, "Mean ARI"),
        (0.928, "Plateau"),
    ]:
        fig.text(
            x,
            0.764,
            title,
            ha="left" if x < 0.23 else "center",
            color=grey,
            size=10,
            weight="bold",
        )
    order = [
        ("original", "default", 650),
        ("original", "crossed", 650),
        ("original", "default", 1300),
        ("bands", "default", 650),
        ("bands", "crossed", 650),
        ("bands", "crossed", 1300),
    ]
    for i, (arm, start, steps) in enumerate(order):
        data = [
            r
            for r in rows
            if (r["arm"], r["start"], int(r["steps"])) == (arm, start, steps)
        ]
        if len(data) != 30:
            raise ValueError("Incomplete cohort")
        v = [float(r["posterior"]) for r in data]
        y = 5 - i
        color = teal if arm == "bands" else "#3C658A"
        jitter = np.random.default_rng(388 + i).uniform(-0.21, 0.21, len(v))
        ax.scatter(v, y + jitter, s=21, color=color, alpha=0.43, linewidth=0)
        ax.scatter(
            mean(v),
            y,
            s=55,
            marker="D",
            color=ink,
            edgecolors="white",
            linewidth=0.8,
            zorder=5,
        )
        for x, text in [
            (0.044, arm.title() if i % 3 == 0 else ""),
            (0.155, start.title()),
            (0.25, f"{steps:,}"),
            (0.82, f"{mean(v):.4f}"),
            (0.928, f"{sum(int(r['plateau']) for r in data)} / 30"),
        ]:
            fig.text(
                x,
                0.195 + 0.555 * (y + 0.5) / 6,
                text,
                ha="left" if x < 0.23 else "center",
                va="center",
                color=ink if x != 0.044 else color,
                weight="bold" if x in (0.044, 0.82) else "normal",
                size=11,
            )
    ax.axhline(2.5, color="#C8D6DC", lw=1)
    fig.text(
        0.044,
        0.088,
        "Dots show test ARI per dataset. Diamonds show means. Plateau counts use the last six ELBO checks.",
        size=10.5,
        color=grey,
    )
    fig.text(
        0.044,
        0.045,
        "Bands changes the covariance pattern and recalibrates the intercept to preserve the target mean of 2.",
        size=10.5,
        color=grey,
    )
    fig.savefig(root / "poisson-comparison.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    render()
