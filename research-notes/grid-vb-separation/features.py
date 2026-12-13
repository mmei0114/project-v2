"""Training-only, noise-aware spectral starts for complete binary responses."""

from backend import Params, design, mode_geometry, loadings
import numpy as np
from scipy.optimize import least_squares
from scipy.special import expit
from sklearn.cluster import KMeans


def validate(d, n):
    if d.x.shape != (n, 50, 12) or d.time.shape != (n, 50) or d.mask.shape != (n, 50):
        raise ValueError("Invalid panel dimensions")
    if d.family != "binary" or d.n != n or d.y.shape != (n, 50) or not d.mask.all():
        raise ValueError("Expected a complete 50-visit binary panel")
    if (
        not np.all(np.isfinite(d.x))
        or not np.all(np.isfinite(d.time))
        or not np.isin(d.y, [0.0, 1.0]).all()
    ):
        raise ValueError("Nonfinite or nonbinary input")
    if not np.all(np.diff(d.time, axis=1) > 0) or d.q != 10:
        raise ValueError("Unordered time or incorrect random-effect dimension")
    if not np.array_equal(d.x, np.broadcast_to(d.x[0], d.x.shape)):
        raise ValueError("The balanced design must be common across subjects")
    np.testing.assert_allclose(d.x, design(d.time, d.q), atol=1e-12, rtol=0)


def shape_matrix(q, par):
    logvar, rho, c = par
    lag = np.abs(np.subtract.outer(np.arange(q), np.arange(q)))
    return np.exp(logvar) * rho**lag * np.cos(lag * np.arccos(c))


def moments(d):
    """Posterior-mode ridge coefficients, skewness correction and local covariances."""
    X = d.x[0]
    scale = 0.72
    u, _, eta = mode_geometry(d, np.zeros_like(d.y), d.x * scale)
    b = u * scale
    prob = expit(eta)
    w = prob * (1 - prob)
    J = np.eye(X.shape[1]) / scale**2 + X.T @ (w[..., None] * X)
    V = np.linalg.inv(J)
    var = ((X @ V) * X).sum(-1)
    # First non-Gaussian term in the conditional mean around a logistic mode.
    skew = -0.5 * (var * w * (1 - 2 * prob)) @ X
    correction = (V @ skew[..., None])[..., 0]
    return b + correction, V


def fit_lags(cov):
    """Fit a damped correlation in coefficient order; separate a diagonal nuisance term."""
    q = len(cov)
    v = np.trace(cov) / q
    corr = np.array([np.diag(cov, h).mean() for h in range(1, q)]) / v
    weights = np.sqrt(np.arange(q - 1, 0, -1))

    def residual(a):
        prop, rho, c = a
        h = shape_matrix(q, [0, rho, c])[0, 1:]
        return weights * (prop * h - corr)

    fits = [
        least_squares(
            residual,
            [0.7, 0.8, c],
            bounds=([0.01, 0.05, -1], [1.0, 0.995, 1.0]),
            ftol=1e-10,
            gtol=1e-10,
            xtol=1e-10,
            max_nfev=150,
        )
        for c in [-0.9, -0.45, 0, 0.5, 0.95]
    ]
    best = min((f for f in fits if f.success), key=lambda r: r.cost)
    return best.x


def preprocess(d, seed, rank=4):
    validate(d, d.n)
    q = d.q
    b, V = moments(d)
    # Standardize only the two non-random coefficients when estimating the rows.
    fixed = b[:, q:]
    centre = np.median(fixed, axis=0)
    spread = np.maximum(1.4826 * np.median(abs(fixed - centre), axis=0), 1e-5)
    # Pooled reliability weighting keeps low-signal coordinates from dominating.
    rel = np.clip(
        1.0 - np.diagonal(V[:, q:, q:], axis1=1, axis2=2).mean(0) / spread**2, 0.15, 1.0
    )
    row = KMeans(2, n_init=20, random_state=seed).fit_predict(
        (fixed - centre) / spread * np.sqrt(rel)
    )
    if np.bincount(row, minlength=2).min() < 2:
        raise ValueError("Too few subjects in an estimated row")
    row_centres = np.stack([b[row == j].mean(0) for j in range(2)])
    residual = b[:, :q] - row_centres[row, :q]
    energy = np.square(residual).sum(1)
    noise = np.trace(V[:, :q, :q], axis1=1, axis2=2)
    # Compare two orthogonal projections of the pooled covariance, excluding
    # the common isotropic term. No labels, scenario or target frequencies.
    pooled = np.cov(residual.T)
    pair = np.diag(pooled).reshape(-1, 2).mean(1)
    band_ss = 2 * np.sum((pair - pair.mean()) ** 2)
    lag_ss = 2 * sum((q - h) * np.diag(pooled, h).mean() ** 2 for h in range(1, q))
    use_bands = band_ss > lag_ss
    # Stabilize the denominator of an individual lag profile, keeping its sign.
    profile = np.column_stack(
        [(residual[:, :-h] * residual[:, h:]).sum(1) for h in range(1, q)]
    )
    if use_bands:
        profile = (residual.reshape(d.n, -1, 2) ** 2).sum(2)
        profile = np.c_[profile, np.cumsum(profile, axis=1)[:, :-1]]
    profile = profile / (energy + 0.20 * noise + 1e-12)[:, None]
    pattern = KMeans(2, n_init=20, random_state=seed).fit_predict(profile)
    if np.bincount(pattern, minlength=2).min() < 3:
        raise ValueError("Too few subjects in an estimated column")
    smooth = []
    diagnostics = []
    for j in range(2):
        take = pattern == j
        c = residual[take]
        weights = energy[take] / (energy[take] + noise[take])
        # Downweight unusually large norms in estimating orientation only.
        weights *= np.minimum(
            1.0, np.quantile(energy[take], 0.90) / (energy[take] + 1e-12)
        )
        C = np.cov(c.T, aweights=weights)
        total = (np.trace(np.cov(c.T)) + noise[take].mean()) / q
        if use_bands:
            power = np.diag(C).reshape(-1, 2).mean(1)
            regular = np.diag(np.repeat(power, 2))
            diagnostics.append(dict(band_power=power.tolist()))
        else:
            prop, rho, cos = fit_lags(C)
            regular = shape_matrix(q, [np.log(total), rho, cos])
            diagnostics.append(
                dict(coherent_fraction=float(prop), rho=float(rho), cosine=float(cos))
            )
        smooth.append(regular)
    A = loadings(np.stack(smooth), rank)
    counts = np.bincount(2 * row + pattern, minlength=4) + 1
    p = Params(
        counts / counts.sum(), np.repeat(row_centres, 2, axis=0), np.tile(A, (2, 1, 1))
    )
    return p, dict(
        rows=np.bincount(row).tolist(),
        columns=np.bincount(pattern).tolist(),
        cells=(counts - 1).tolist(),
        row_scales=spread.tolist(),
        reliability=rel.tolist(),
        method="band" if use_bands else "lag",
        lag_ss=lag_ss,
        band_ss=band_ss,
        fits=diagnostics,
    )
