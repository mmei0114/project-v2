"""Render comparable signed and aligned recovery panels for the three archived fits."""
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize

from adaptive_mcem import fitted
from report import LABELS, collect
from run import METHODS, ROOT


def save(fig, name):
    path = ROOT / "figures" / name
    for ext in (".png", ".pdf"):
        fig.savefig(path.with_suffix(ext), dpi=150)
    plt.close(fig)


def matrix_panel(stacks, rows, columns, title, limit, name, visit_time=None):
    fig, axes = plt.subplots(3, len(columns), figsize=(2.4 * len(columns) + 0.6, 7.1), layout="constrained")
    norm = Normalize(-limit, limit)
    size = stacks[0].shape[-1]
    if visit_time is None:
        extent = (.5, size + .5)
        marks = [1, size]
    else:
        pad = (visit_time[1] - visit_time[0]) / 2
        extent = (visit_time[0] - pad, visit_time[-1] + pad)
        marks = [visit_time[0], .5, visit_time[-1]]
    for i, (label, values) in enumerate(zip(rows, stacks)):
        for j, (ax, matrix) in enumerate(zip(axes[i], values)):
            img = ax.imshow(matrix, cmap="RdBu", norm=norm, interpolation="nearest", extent=(*extent, *extent[::-1]))
            if i == 0:
                ax.set_title(columns[j], fontsize=10)
            if j == 0:
                ax.set_ylabel(label, fontsize=10)
            ax.set_xticks(marks if i == 2 else [])
            ax.set_yticks(marks if j == 0 else [])
    fig.suptitle(title)
    fig.colorbar(img, ax=axes, shrink=.77, pad=.02)
    save(fig, name)


def correlations(d):
    sd = np.sqrt(d.diagonal(axis1=-2, axis2=-1))
    scale = sd[..., :, None] * sd[..., None, :]
    return np.divide(d, scale, out=np.full_like(d, np.nan), where=scale > 0)


def diagnostic_curves(truth, target, estimates, average, name, transform, ylabel, baseline=False):
    fig, axes = plt.subplots(2, 2, figsize=(9, 6.4), sharex=True, sharey=True, layout="constrained")
    for k, ax in enumerate(axes.flat):
        y = transform(truth[k])
        x = np.arange(len(y)) + (0 if baseline else 1)
        for i, d in enumerate(estimates, 1):
            ax.plot(x, transform(d[k]), c="#758392", lw=.9, alpha=.6, label="Individual fits" if i == 1 else "_nolegend_")
        ax.plot(x, y, c="#191f25", lw=2.2, label="Full truth")
        ax.plot(x, transform(target[k]), c="#D38436", ls="--", lw=1.8, label="PCA target")
        ax.plot(x, transform(average[k]), c="#245E91", marker="o", ms=3, lw=1.7, label="Mean of aligned matrices")
        if baseline:
            ax.axhline(0, c="0.6", lw=.7)
        ax.set_title(f"Class {k + 1}")
        ax.set_xticks(x)
        ax.grid(axis="y", alpha=.2)
    axes[0, 0].legend(loc="best", fontsize=8)
    fig.supxlabel("Coefficient lag h" if baseline else "Eigenvalue index")
    fig.supylabel(ylabel)
    save(fig, name)


def marginal_panel(design):
    time = np.array(design["visit_time"])
    real = np.array(design["marginal_probability"])
    pca = np.array(design["pca_marginal_probability"])
    fig, axes = plt.subplots(2, 2, figsize=(9, 5.9), sharex=True, layout="constrained",
                             gridspec_kw={"height_ratios": [2, 1]})
    for j, label in enumerate("AB"):
        top, bottom = axes[:, j]
        for k, cov in enumerate("AB"):
            color = ("#B84F47", "#245E91")[k]
            top.plot(time, real[j, k], c=color, lw=2, label=f"Full truth, covariance {cov}")
            top.plot(time, pca[j, k], c=color, ls="--", label=f"PCA target, covariance {cov}")
        for curves, style, label_ in ((real, "-", "Full truth"), (pca, "--", "PCA target")):
            bottom.plot(time, curves[j, 0] - curves[j, 1], ls=style, c="#333333", label=label_)
        bottom.axhline(0, c="0.65", lw=.7)
        top.set_title(f"Fixed-effect group {label}")
        for ax in (top, bottom):
            ax.grid(axis="y", alpha=.2)
    axes[0, 1].sharey(axes[0, 0])
    axes[1, 1].sharey(axes[1, 0])
    axes[0, 0].set_ylabel("Marginal Pr(Y = 1)")
    axes[1, 0].set_ylabel("A minus B")
    axes[0, 0].legend(fontsize=7)
    axes[1, 0].legend(fontsize=7)
    fig.supxlabel("Visit time")
    save(fig, "marginals")


def confusion_panel(rows, name, title):
    fig, axes = plt.subplots(2, 3, figsize=(9, 6), layout="constrained")
    for i, phase in enumerate(("train", "test")):
        for j, method in enumerate(METHODS):
            ax = axes[i, j]
            counts = np.sum([r["assessment"][phase][method]["confusion"] for r in rows], axis=0)
            totals = counts.sum(axis=1, keepdims=True)
            rates = np.divide(counts, totals, out=np.zeros((4, 4), dtype=float), where=totals > 0)
            img = ax.imshow(rates, cmap="Blues", vmin=0, vmax=1)
            for (y, x), count in np.ndenumerate(counts):
                ax.text(x, y, str(count), ha="center", va="center", color="white" if rates[y, x] > .55 else ".12")
            ax.set_xticks(range(4), range(1, 5))
            ax.set_yticks(range(4), range(1, 5))
            if j == 0:
                ax.set_ylabel(f"{phase.capitalize()} true class")
            if i == 0:
                ax.set_title(LABELS[method], fontsize=10)
    fig.supxlabel("Predicted class")
    fig.suptitle(title)
    fig.colorbar(img, ax=axes, shrink=.8, label="Within-class fraction")
    save(fig, name)


def main():
    _, truth, target, design, rows = collect()
    (ROOT / "figures").mkdir(exist_ok=True)
    d0, dp = truth.D, target.D
    estimates = np.stack([fitted(r["aligned"]).D for r in rows])
    average = estimates.mean(axis=0)
    Z = np.array(design["Z"])
    time = np.array(design["visit_time"])
    pairs = [(0, 1), (0, 3), (2, 1), (2, 3), (0, 2), (1, 3)]

    def contrasts(d):
        return np.stack([d[i] - d[j] for i, j in pairs])

    classes = [f"Class {i}" for i in range(1, 5)]
    panels = [
        ("covariance", "Coefficient covariance", lambda d: d, classes, None),
        ("correlation", "Coefficient correlation", correlations, classes, None),
        ("difference", "Class covariance contrasts", contrasts, [f"{i + 1} minus {j + 1}" for i, j in pairs], None),
        ("longitudinal", "Visit covariance ZDZᵀ", lambda d: Z @ d @ Z.T, classes, time),
    ]
    for name, title, transform, labels, dates in panels:
        base, pca = transform(d0), transform(dp)
        fitted_panels = [transform(d) for d in [average, *estimates]]
        limit = 1.0 if name == "correlation" else np.max(np.abs(np.stack([base, pca, *fitted_panels])))
        for i, d in enumerate(fitted_panels):
            fit_label = "Mean of aligned fits" if i == 0 else f"Fit {i}"
            if name == "correlation" and i == 0:
                fit_label = "Correlation of mean covariance"
            output = name if i == 0 else f"{name}-rep{i:02d}"
            matrix_panel([base, pca, d], ["Full truth", "PCA target", fit_label], labels, title, limit, output, dates)

    def spectrum(d):
        return np.linalg.eigvalsh(d)[::-1].clip(0)

    def lag(d):
        return np.array([np.diag(d, h).mean() for h in range(len(d))])

    diagnostic_curves(d0, dp, estimates, average, "spectrum", spectrum, "Covariance eigenvalue")
    diagnostic_curves(d0, dp, estimates, average, "subdiagonal", lag, "Mean covariance", baseline=True)
    marginal_panel(design)
    confusion_panel(rows, "confusion", "Confusion counts pooled across all three replicates")
    for r in rows:
        i = r["rep"]
        confusion_panel([r], f"confusion-rep{i:02d}", f"Confusion counts for replicate {i}")


if __name__ == "__main__":
    main()
