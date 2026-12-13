"""Logistic variational mixture with training-only anchors and crossed pooling."""

from backend import Params, integrate
import numpy as np
from scipy.linalg import block_diag, helmert, orthogonal_procrustes
from scipy.special import softmax, logsumexp
from features import preprocess, validate


def design_blocks(x, q, r):
    # eta_t = (1, u.T) @ B_t @ theta, theta = [beta, vec(A.T)].
    T, p = x.shape
    B = np.zeros((T, 1 + r, p + r * q))
    B[:, 0, :p] = x
    for j in range(r):
        B[:, 1 + j, p + j * q : p + (j + 1) * q] = x[:, :q]
    return B


def local(kappa, xi, B, mu, cov):
    n, r = len(kappa), B.shape[1] - 1
    # First and second moments of B_t theta under q(theta_k).
    a = B @ mu
    R = B @ (cov + np.outer(mu, mu)) @ B.swapaxes(1, 2)
    w = 0.5 * np.tanh(0.5 * xi) / xi
    precision = np.eye(r) + (w @ R[:, 1:, 1:].reshape(-1, r * r)).reshape(n, r, r)
    h = kappa @ a[:, 1:] - w @ R[:, 1:, 0]
    V = np.linalg.inv(precision)
    m = (V @ h[..., None])[..., 0]
    e = np.column_stack([np.ones(n), m])
    E = e[:, :, None] * e[:, None, :]
    E[:, 1:, 1:] += V
    # Tighten the logistic bound and then optimize the label factor.
    sq = E.reshape(n, -1) @ R.reshape(len(B), -1).T
    xi = np.sqrt(np.maximum(sq, 1e-16))
    ell = (kappa * (e @ a.T) - np.logaddexp(0.5 * xi, -0.5 * xi)).sum(1)
    kl = 0.5 * (
        E[:, 1:, 1:].trace(axis1=1, axis2=2) - r + np.linalg.slogdet(precision)[1]
    )
    return ell - kl, e, E, xi


def normal_kl(m, V, precision):
    """KL to a centered normal prior of diagonal precision. Batch over classes."""
    return 0.5 * (
        (
            (np.diagonal(V, axis1=-2, axis2=-1) + m * m) * precision
            - 1
            - np.log(precision)
        ).sum()
        - np.linalg.slogdet(V)[1].sum()
    )


class CrossPosterior:
    """Gauge alignment followed by a Gaussian update on paired differences."""

    def __init__(self, fit, p, q, r):
        self.p, self.q, self.r = p, q, r
        self.pi = softmax(helmert(4).T @ fit["z"])

        m = fit["mu"].copy()
        V = fit["V"].copy()
        w = p + q * r
        self.w = w
        for left, right in [(0, 2), (1, 3)]:
            origin, other = [m[j, p:].reshape(r, q).T for j in [left, right]]
            R = orthogonal_procrustes(other, origin)[0]
            U = block_diag(np.eye(p), np.kron(R.T, np.eye(q)))
            m[right] = U @ m[right]
            V[right] = U @ V[right] @ U.T
        self.m, self.V = m.ravel(), block_diag(*V)
        blocks = np.eye(4 * w).reshape(4, w, -1)
        self.H = np.vstack(
            [
                blocks[0, :p] - blocks[1, :p],
                blocks[2, :p] - blocks[3, :p],
                blocks[0, p:] - blocks[2, p:],
                blocks[1, p:] - blocks[3, p:],
            ]
        )
        self.G = self.V @ self.H.T
        self.S = self.H @ self.G
        self.delta = self.H @ self.m
        self.v = np.diag(self.S)

    def pool(self, row, col, need_variance=True):
        # Pseudo-observe H theta=0 with variance v*(1-s)/s. At s=1 impose equality.
        s = np.repeat([float(row), float(col)], [2 * self.p, 2 * self.q * self.r])
        if not np.isfinite(s).all() or np.any((s < 0) | (s > 1)):
            raise ValueError("Shrinkage strengths must be in [0,1].")
        keep = s > 0
        if not keep.any():
            return self.m, self.V if need_variance else None
        system = self.S[np.ix_(keep, keep)] + np.diag(
            self.v[keep] * (1 - s[keep]) / s[keep]
        )
        G = self.G[:, keep]
        m = self.m - G @ np.linalg.solve(system, self.delta[keep])
        if not need_variance:
            return m, None
        C = self.V - G @ np.linalg.solve(system, G.T)
        return m, (C + C.T) / 2

    def point(self, row, col):
        m, _ = self.pool(row, col, False)
        a = m.reshape(4, self.w)
        return Params(
            self.pi,
            a[:, : self.p],
            a[:, self.p :].reshape(4, self.r, self.q).transpose(0, 2, 1),
        )


def coarse_to_fine(objective, levels=3):
    memo = {}
    center = (0.5, 0.5)
    for stage in range(levels):
        step = 2.0 ** (-stage - 1)
        for a in (-1, 0, 1):
            for b in (-1, 0, 1):
                key = (center[0] + a * step, center[1] + b * step)
                if min(key) >= 0 and max(key) <= 1 and key not in memo:
                    val = float(objective(*key))
                    if not np.isfinite(val):
                        raise ArithmeticError("non-finite validation log likelihood")
                    memo[key] = (val, stage + 1)
        center = max(memo, key=lambda k: (memo[k][0], sum(k)))
    return center, [
        dict(row=k[0], column=k[1], score=v[0], stage=v[1]) for k, v in memo.items()
    ]


def fit(d, initial, anchored=True, max_steps=600, tol=2e-6):
    """With anchored=False use the original prior scales and zero loading centres."""
    K, q, r = initial.A.shape
    n, p = d.n, d.x.shape[-1]
    B = design_blocks(d.x[0], q, r)
    H = helmert(K).T
    z = H.T @ np.log(initial.pi)
    zvar = 1 / (1 + n / 2)
    mu = np.c_[initial.beta, initial.A.transpose(0, 2, 1).reshape(K, -1)]
    # With the empirical prior, constrain *deviations* from training-only spectral centres.
    centre = np.zeros_like(mu)
    if anchored:
        centre[:, p:] = mu[:, p:]
    std_b, std_a = (0.32, 0.055) if anchored else (1.25, 0.65)
    prior = np.r_[np.full(p, 1 / std_b**2), np.full(q * r, 1 / std_a**2)]
    cov = np.repeat((0.05**2 * np.eye(len(prior)))[None], K, axis=0)
    xi = np.ones((K, *d.y.shape))
    kappa = d.y - 0.5
    trace = []
    for it in range(1, max_steps + 1):
        pieces = [local(kappa, xi[k], B, mu[k], cov[k]) for k in range(K)]
        logits = H @ z
        W = np.column_stack([a[0] for a in pieces]) + logits
        tau = softmax(W, axis=1)
        bound = (
            logsumexp(W, axis=1).sum()
            - n * (logsumexp(logits) + (K - 1) * zvar / 4)
            - normal_kl(mu - centre, cov, prior)
            - normal_kl(z, zvar * np.eye(K - 1), np.ones(K - 1))
        ) / n
        if not np.isfinite(bound) or (trace and bound < trace[-1] - 1e-9):
            raise ArithmeticError("Invalid variational objective")
        trace.append(float(bound))
        done = it >= 4 and max(np.diff(trace[-4:])) < tol
        if done or it == max_steps:
            break
        z += zvar * (H.T @ (tau.sum(0) - n * softmax(logits)) - z)
        for k, (_, e, E, x) in enumerate(pieces):
            xi[k] = x
            mass = tau[:, k, None]
            S = ((mass * 0.5 * np.tanh(0.5 * x) / x).T @ E.reshape(n, -1)).reshape(
                len(B), r + 1, r + 1
            )
            J = np.diag(prior) + (B.swapaxes(1, 2) @ S @ B).sum(0)
            h = (B.swapaxes(1, 2) @ ((kappa * mass).T @ e)[..., None]).sum(0)[
                :, 0
            ] + prior * centre[k]
            V = np.linalg.inv(J)
            mu[k] = V @ h
            cov[k] = 0.5 * (V + V.T)
    post = CrossPosterior(dict(mu=mu, V=cov, z=z), p, q, r)
    return post, dict(
        steps=it,
        converged=bool(done),
        trace=trace,
        loading_sd=std_a,
        beta_sd=std_b,
        expected_sizes=tau.sum(0).tolist(),
    )


def choose(train, seed, anchored):
    idx = np.random.default_rng([seed, 158]).permutation(train.n)
    ids = idx[: train.n // 5]
    sub = train.take(idx[train.n // 5 :])
    valid = train.take(ids)
    start, features = preprocess(sub, seed)
    posterior, info = fit(sub, start, anchored)

    def objective(a, b):
        return integrate(valid, posterior.point(a, b), 6, seed + 77)["ll"] / valid.n

    pair, grid = coarse_to_fine(objective)
    return pair, dict(
        validation_ids=ids.tolist(), preprocessing=features, fit=info, grid=grid
    )


def train_only(train, seed, anchored=True):
    validate(train, 400)
    pair, selection = choose(train, seed, anchored)
    start, features = preprocess(train, seed)
    post, info = fit(train, start, anchored)
    return post, dict(choice=pair, selection=selection, features=features, fit=info)
