"""Simple row and column averaging of fitted repository VB parameters."""

from backend import Params, loadings
from grid_vb import coarse_to_fine
from model import integrate
import numpy as np

# For each row of this array, indices k and pairs[k] are partners.
PAIRS = np.array([[1, 0, 3, 2], [2, 3, 0, 1], [3, 2, 1, 0]])


def partners(p, start):
    """Keep crossed indices or reconstruct a 2x2 layout without using any labels."""
    if start == "crossed":
        return PAIRS[0], PAIRS[1]
    if start != "default":
        raise ValueError(start)
    row = min(range(3), key=lambda j: np.sum((p.beta - p.beta[PAIRS[j]]) ** 2))
    col = min(
        (j for j in range(3) if j != row),
        key=lambda j: np.sum((p.D - p.D[PAIRS[j]]) ** 2),
    )
    return PAIRS[row], PAIRS[col]


def average_diagonals(D):
    """Average equal coefficient lags, preserving the diagonal sum."""
    q = D.shape[-1]
    means = np.stack(
        [np.diagonal(D, offset=h, axis1=-2, axis2=-1).mean(-1) for h in range(q)],
        axis=-1,
    )
    return means[..., np.abs(np.subtract.outer(np.arange(q), np.arange(q)))]


def pool(p, pairs, row, column, smooth=False):
    """Mix the original estimate with a group mean, retaining its original rank."""
    if not (0 <= row <= 1 and 0 <= column <= 1):
        raise ValueError("Strengths must lie in [0,1]")
    rows, cols = pairs
    beta = p.beta + row * ((p.beta + p.beta[rows]) * 0.5 - p.beta)
    A = p.A
    if column:
        target = 0.5 * (p.D + p.D[cols])
        if smooth:
            target = average_diagonals(target)
        # Average covariances, never loadings whose signs and rotations are arbitrary.
        A = loadings((1 - column) * p.D + column * target, p.A.shape[-1])
    return Params(p.pi, beta, A)


def tune(pilots):
    """Select a single rule for future datasets using only pilot log likelihoods."""
    candidates = []
    for smooth in (False, True):

        def score(a, b):
            ll = [
                integrate(d, pool(p, pairs, a, b, smooth), 6, seed)["ll"] / d.n
                for d, p, pairs, seed in pilots
            ]
            return np.mean(ll)

        _, grid = coarse_to_fine(score)
        candidates.extend(dict(smooth=smooth, **point) for point in grid)
    # Prefer simpler rules when scores tie.
    return max(candidates, key=lambda x: (x["score"], not x["smooth"])), candidates
