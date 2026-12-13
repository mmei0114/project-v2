"""Independent replications of a paired, four-class binary mixture GLMM."""

import json
from backend import ARCHIVE, Data, Params, design
import numpy as np
from scipy.special import expit


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


BASE = read(ARCHIVE / "truth/design.json")
SEEDS = read(ARCHIVE / "manifest/seeds.json")
X = np.array(BASE["X"])
TIMES = np.array(BASE["visit_time"])
np.testing.assert_allclose(X, design(TIMES, 10), atol=1e-13, rtol=0)


def parameters(scale=None, floor=0.005, row=1.0):
    """Scale is total coefficient variance. None keeps the archive covariance."""
    p = Params(*(np.array(BASE["truth"][key]) for key in ("pi", "beta", "A")))
    if scale is not None:
        # Two disjoint bands of Fourier pairs. Equal trace and pointwise variance.
        high = (scale - 6 * floor) / 4
        if not 0 < floor < high:
            raise ValueError("Expected positive background and larger signal.")
        variances = np.array(
            [[high, high, floor, floor, floor], [floor, floor, floor, high, high]]
        )
        variances = np.tile(np.repeat(variances, 2, axis=1), (2, 1))
        p.A = np.sqrt(variances)[:, :, None] * np.eye(10)
    center = p.beta.mean(0)
    if row != 1:
        p.beta = center + row * (p.beta - center)
    return p


def sample(rep, p):
    """Use the same labels, normal draws and uniforms across all arms of a pair."""
    if not 1 <= rep <= len(SEEDS):
        raise ValueError("Invalid replication ID")
    s = SEEDS[rep - 1]
    if s["rep"] != rep:
        raise ValueError("Seed index mismatch")
    data, truth = [], []
    for field, n in (("data_seed", 400), ("test_seed", 120)):
        rng = np.random.default_rng(s[field])
        z = rng.choice(4, n, p=p.pi)
        b = (p.A[z] @ rng.normal(size=(n, 10, 1)))[..., 0]
        eta = p.beta[z] @ X.T + b @ X[:, :10].T
        y = (rng.random((n, 50)) < expit(eta)).astype(float)
        data.append(
            Data(
                np.broadcast_to(X, (n, *X.shape)),
                y,
                np.ones_like(y, bool),
                np.broadcast_to(TIMES, y.shape),
                10,
            )
        )
        truth.append(z)
    return data[0], data[1], truth, s["init_seed"]
