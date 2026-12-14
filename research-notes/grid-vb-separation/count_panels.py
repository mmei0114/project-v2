"""Period-3 Poisson generator. Retain all counts, including all-zero panels."""

from backend import Data
from panels import parameters, SEEDS, TIMES, X
import numpy as np
from scipy.stats import poisson

Z = X[:, :10]
TRACE = float(np.trace(parameters().D[0]))


def count_parameters(scale=None, row=1.0):
    p = parameters(scale, row=row)
    v = np.einsum("ti,kij,tj->kt", Z, p.D, Z)
    raw = np.sum(p.pi[:, None] * np.exp(p.beta @ X.T + 0.5 * v)) / len(X)
    p.beta[:, 10] += np.log(2.0 / raw)
    return p


def sample_count(rep, p):
    if not 1 <= rep <= len(SEEDS) or SEEDS[rep - 1]["rep"] != rep:
        raise ValueError("Invalid seed index")
    s = SEEDS[rep - 1]
    parts = []
    for key, n in (("data_seed", 400), ("test_seed", 120)):
        rng = np.random.default_rng(s[key])
        z = rng.choice(4, n, p=p.pi)
        b = (p.A[z] @ rng.normal(size=(n, 10, 1)))[..., 0]
        eta = p.beta[z] @ X.T + b @ Z.T
        y = poisson.ppf(rng.uniform(size=(n, len(X))), np.exp(eta))
        if not (np.isfinite(y).all() and (y >= 0).all() and (y == np.floor(y)).all()):
            raise ValueError("Invalid counts")
        d = Data(
            np.broadcast_to(X, (n, *X.shape)),
            y,
            np.ones_like(y, bool),
            np.broadcast_to(TIMES, y.shape),
            10,
            "poisson",
        )
        parts.append((d, z))
    return parts[0], parts[1], s
