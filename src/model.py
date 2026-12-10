"""Finite-dimensional mixture GLMM, simulation and observed likelihood integration."""
from dataclasses import dataclass, replace
import numpy as np
from scipy.special import expit, gammaln, logsumexp, ndtri, chdtri
from scipy.stats import qmc
from sklearn.cluster import KMeans


@dataclass
class Data:
    x: np.ndarray
    y: np.ndarray
    mask: np.ndarray
    time: np.ndarray
    q: int
    family: str = "binary"
    size: float = 3.

    @property
    def z(self):
        return self.x[..., :self.q]

    @property
    def n(self):
        return len(self.y)

    def take(self, ids):
        return replace(self, x=self.x[ids], y=self.y[ids], mask=self.mask[ids],
                       time=self.time[ids])


@dataclass
class Params:
    pi: np.ndarray
    beta: np.ndarray
    A: np.ndarray

    @property
    def D(self):
        return self.A @ self.A.swapaxes(-2, -1)

    def take(self, ids):
        return Params(self.pi[ids], self.beta[ids], self.A[ids])


def design(t, q):
    angles = 2*np.pi*t[..., None]*np.arange(1, q//2+1)
    basis = np.stack([np.cos(angles), np.sin(angles)], axis=-1)
    return np.concatenate([np.sqrt(2)*basis.reshape(*t.shape, q),
                           np.ones_like(t[..., None]),
                           np.sqrt(2)*np.cos(2*np.pi*(q//2+1)*t[..., None])], axis=-1)


def truth(q, scenario="main", delta=.6, variance=1., contrast=1.):
    if q % 2 or q < 6:
        raise ValueError("The simulation uses at least three harmonic pairs.")
    m = q//2
    small = np.geomspace(.10, .05, m-2)
    a = np.r_[1.1, .65, small]
    b = np.r_[small[0], .65, 1.1, small[1:]]
    if scenario == "eigenvalue":
        b = a.copy()
        b[:2] += [-.35, .35]
    elif scenario == "tail":
        a[2:4] = [.32, .05]
        b = a.copy()
        b[2:4] = [.05, .32]
    elif scenario == "slow":
        a = np.linspace(1.1, .32, m)
        b = a.copy()
        b[[0, -1]] = a[[-1, 0]]
    b = a + contrast*(b-a)
    spectra = variance*np.repeat([a, b, a, b], 2, axis=1)
    beta0 = np.zeros(q+2)
    beta0[[0, 3, q]] = [.24, -.18, -.45]
    direction = np.zeros(q+2)
    direction[[2, 5, -1]] = [.26, -.35, .9]
    beta = beta0 + delta*np.array([1, 1, -1, -1])[:, None]*direction
    return Params(np.full(4, .25), beta, np.eye(q)*np.sqrt(spectra[:, None, :]))


def simulate(seed, n=400, T=50, q=10, family="binary", irregular=False, **kwargs):
    rng = np.random.default_rng(seed)
    par = truth(q, **kwargs)
    if irregular:
        t = np.sort((np.arange(T) + rng.uniform(size=(n, T)))/T, axis=1)
        lengths = rng.integers(max(2, int(.55*T)), T+1, n)
        order = rng.random((n, T)).argsort(axis=1).argsort(axis=1)
        mask = order < lengths[:, None]
    elif T < q+2:
        # Vary the short schedules to retain population-level design rank.
        t = np.sort((np.arange(T)+rng.uniform(size=(n, T)))/T, axis=1)
        mask = np.ones((n, T), dtype=bool)
    else:
        t = np.broadcast_to((np.arange(T)+.37)/T, (n, T))
        mask = np.ones((n, T), dtype=bool)
    x = design(t, q)
    label = rng.choice(4, n, p=par.pi)
    b = (par.A[label] @ rng.normal(size=(n, q, 1)))[..., 0]
    eta = (x @ par.beta[label, :, None] + x[..., :q] @ b[..., None])[..., 0]
    if family == "binary":
        y = rng.binomial(1, expit(eta))
    elif family == "poisson":
        y = rng.poisson(np.exp(eta))
    elif family == "nb":
        y = rng.negative_binomial(3., expit(np.log(3.)-eta))
    else:
        raise ValueError(f"Unknown family {family}")
    return Data(x, y.astype(float)*mask, mask, t, q, family), label, par


def logkernel(d, e, y):
    if d.family == "binary":
        return -np.logaddexp(0., (1.-2*y)*e)
    if d.family == "poisson":
        return y*e-np.exp(e)
    offset = e-np.log(d.size)
    return -y*np.logaddexp(0., -offset)-d.size*np.logaddexp(0., offset)


def score(d, e, y):
    if d.family == "binary":
        return y-expit(e)
    if d.family == "poisson":
        return y-np.exp(e)
    return y-(y+d.size)*expit(e-np.log(d.size))


def curvature(d, e, y):
    if d.family == "poisson":
        return np.exp(e)
    if d.family == "binary":
        return expit(e)*expit(-e)
    offset = e-np.log(d.size)
    return (y+d.size)*expit(offset)*expit(-offset)


def constants(d):
    if d.family == "binary":
        return np.zeros(d.n)
    if d.family == "poisson":
        return (-gammaln(d.y+1)*d.mask).sum(1)
    return ((gammaln(d.y+d.size)-gammaln(d.size)-gammaln(d.y+1))*d.mask).sum(1)


def loadings(D, rank):
    eig, v = np.linalg.eigh(D)
    return v[..., -rank:][..., ::-1]*np.sqrt(np.maximum(eig[..., -rank:][..., ::-1], 0.))[..., None, :]


def predictors(d, p):
    return np.einsum("itp,kp->kit", d.x, p.beta), d.z[None] @ p.A[:, None]


def mode_geometry(d, base, w):
    """Damped Newton for the conditional log posterior; curvature is strictly positive."""
    n, _, r = w.shape
    u = np.zeros((n, r))
    y = d.y
    mask = d.mask
    identity = np.eye(r)
    for _ in range(30):
        e = base + (w @ u[..., None])[..., 0]
        h = identity + w.swapaxes(1, 2) @ (w*(curvature(d, e, y)*mask)[..., None])
        g = (w.swapaxes(1, 2) @ (score(d, e, y)*mask)[..., None])[..., 0]-u
        if np.max(np.abs(g)) < 1e-7:
            break
        delta = np.linalg.solve(h, g[..., None])[..., 0]
        old = (logkernel(d, e, y)*mask).sum(1)-.5*(u*u).sum(1)
        trial = u+delta
        with np.errstate(over="ignore", invalid="ignore"):
            for _ in range(26):
                et = base + (w @ trial[..., None])[..., 0]
                new = (logkernel(d, et, y)*mask).sum(1)-.5*(trial*trial).sum(1)
                bad = ~(new >= old-1e-10)
                if not np.any(bad):
                    break
                trial[bad] = (trial[bad]+u[bad])*.5
        u = trial
    e = base + (w @ u[..., None])[..., 0]
    h = identity + w.swapaxes(1, 2) @ (w*(curvature(d, e, y)*mask)[..., None])
    root = np.linalg.cholesky(np.linalg.inv(h)*1.15)
    return u, root, e


DF = 7.


def t_kernel(u, mode, invroot):
    z = (invroot @ (u-mode)[..., None])[..., 0]
    return -.5*(DF+u.shape[-1])*np.log1p((z*z).sum(-1)/DF)


def integrate(d, p, power=8, seed=0, gradient=False, moments=False):
    """Scrambled Sobol importance quadrature with a posterior-informed t proposal."""
    base, W = predictors(d, p)
    K, n, T, r = W.shape
    s = qmc.Sobol(r+1, scramble=True, seed=seed).random_base2(power)
    s = np.clip(s, 1e-14, 1-1e-14)
    t = ndtri(s[:, :r])*np.sqrt(DF/chdtri(DF, s[:, -1:]))
    t_log = (gammaln((DF+r)/2)-gammaln(DF/2)-r/2*np.log(DF*np.pi)
             -(DF+r)/2*np.log1p((t*t).sum(1)/DF))
    logm, ess = np.empty((n, K)), np.empty((n, K))
    grad = np.empty((K, n, d.x.shape[-1]+d.q*r)) if gradient else None
    mean, second = np.empty((n, K, r)), np.empty((n, K, r))
    batch = max(1, min(64, int(1_500_000/(T*len(t)))))
    for k in range(K):
        mode, root, _ = mode_geometry(d, base[k], W[k])
        det = np.log(np.diagonal(root, axis1=-2, axis2=-1)).sum(-1)
        for start in range(0, n, batch):
            ix = slice(start, start+batch)
            u = mode[ix, None, :] + t @ root[ix].swapaxes(-2, -1)
            e = base[k, ix, None, :] + u @ W[k, ix].swapaxes(-2, -1)
            y, mask = d.y[ix, None, :], d.mask[ix, None, :]
            with np.errstate(over="ignore"):
                logw = (logkernel(d, e, y)*mask).sum(-1)-.5*(u*u).sum(-1)
            logw += det[ix, None]-.5*r*np.log(2*np.pi)-t_log
            norm = logsumexp(logw, axis=1)
            v = np.exp(logw-norm[:, None])
            logm[ix, k] = norm-np.log(len(t))
            ess[ix, k] = 1/(v*v).sum(1)
            if moments:
                mean[ix, k] = (u*v[..., None]).sum(1)
                second[ix, k] = (u*u*v[..., None]).sum(1)
            if gradient:
                g = score(d, e, y)*mask*v[..., None]
                gb = (g.sum(1)[:, None, :] @ d.x[ix])[:, 0]
                ga = d.z[ix].swapaxes(-2, -1) @ (g.swapaxes(-2, -1) @ u)
                grad[k, ix] = np.concatenate([gb, ga.reshape(len(g), -1)], axis=1)
    joint = logm+np.log(p.pi)
    li = logsumexp(joint, axis=1)
    tau = np.exp(joint-li[:, None])
    ans = dict(ll=float((li+constants(d)).sum()), tau=tau, ess=ess, logm=logm,
               mean=mean if moments else None, second=second if moments else None)
    if gradient:
        g = (tau.T[..., None]*grad).sum(1)
        ans["stationarity"] = float(max(np.max(np.abs(g))/d.mask.sum(),
                                       np.max(np.abs(tau.mean(0)-p.pi))))
    return ans


def initialize(d, K, r, seed, mode=0):
    """Ridge subject regressions seed k-means and within-group loading estimates."""
    p = d.x.shape[-1]
    zero = np.zeros((d.n, d.y.shape[1]))
    coef, _, _ = mode_geometry(d, zero, d.x*.72)
    coef *= .72
    a = coef[:, :d.q]
    energy = np.log1p(a*a)
    if mode % 3 == 0:
        weight = np.r_[np.full(d.q, .38), np.ones(p-d.q)]
        if p>d.q:
            weight[-1] = 2.
        features = np.c_[coef*weight, 1.6*energy]
    elif mode % 3 == 1:
        features = np.c_[coef, energy]
    else:
        features = np.c_[coef, 2.2*energy]
    kmeans = KMeans(K, n_init=1, random_state=seed)
    labels = kmeans.fit_predict(features)
    beta, A, pi = [], [], []
    pooled = np.cov(a, rowvar=False) + .10*np.eye(d.q)
    for k in range(K):
        selected = labels == k
        pi.append(max(1, selected.sum()))
        beta.append(coef[selected].mean(0) if selected.any() else coef.mean(0))
        cov = np.cov(a[selected], rowvar=False) if selected.sum() >= 3 else pooled
        A.append(loadings(.85*cov+.15*pooled, r))
    return Params(np.array(pi)/sum(pi), np.stack(beta), np.stack(A))
