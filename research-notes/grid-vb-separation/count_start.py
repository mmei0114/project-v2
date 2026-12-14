"""Simple Poisson ridge start, two fixed-effect rows and two covariance columns."""

from backend import Params, mode_geometry, loadings
from sklearn.cluster import KMeans
import numpy as np


def crossed(d, seed):
    if (
        d.family != "poisson"
        or not d.mask.all()
        or d.q != 10
        or d.x.shape != (400, 50, 12)
    ):
        raise ValueError("Expected a complete 400 x 50 Poisson training panel")
    if not np.all(np.isfinite(d.y) & (d.y >= 0) & (d.y == np.floor(d.y))):
        raise ValueError("Invalid counts")
    # Only center the starting log intercept. No change to any y or the VB likelihood.
    offset = np.log(np.median((d.y.sum(1) + 0.5) / d.y.shape[1]))
    u, _, _ = mode_geometry(d, np.full_like(d.y, offset, dtype=float), 0.72 * d.x)
    b = 0.72 * u
    b[:, 10] += offset

    def groups(x):
        return KMeans(2, n_init=20, random_state=seed).fit_predict(x)

    row = groups(b[:, 11:])
    if np.bincount(row, minlength=2).min() < 2:
        raise ValueError("Insufficient subjects to estimate both rows")
    beta = np.stack([b[row == j].mean(0) for j in range(2)])
    residual = b[:, :10] - beta[row, :10]
    energy = (residual.reshape(d.n, 5, 2) ** 2).sum(-1)
    power = energy / (energy.sum(1, keepdims=True) + 0.1)
    col = groups(np.c_[power, np.cumsum(power, axis=1)[:, :-1]])
    if np.bincount(col, minlength=2).min() < 3:
        raise ValueError("Insufficient subjects to estimate both columns")
    C = np.stack([np.cov(residual[col == j].T) for j in range(2)])
    A = loadings(C, 4)
    counts = np.bincount(2 * row + col, minlength=4) + 1
    return Params(
        counts / counts.sum(), np.repeat(beta, 2, axis=0), np.tile(A, (2, 1, 1))
    )
