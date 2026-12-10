"""Rank-normalized chain summaries and matched kernel comparisons."""
from time import perf_counter
import numpy as np
from scipy.special import ndtri
from scipy.stats import rankdata
from model import integrate
from mcem import Kernel


def normalized(a):
    return ndtri((rankdata(a, method="average").reshape(a.shape)-.375)/(a.size+.25))


def split(a):
    h = a.shape[1]//2
    return np.concatenate([a[:, :h], a[:, -h:]], axis=0)


def variance(a):
    W = np.var(a, ddof=1, axis=1).mean()
    B = a.shape[1]*np.var(a.mean(1), ddof=1)
    return W, (1-1/a.shape[1])*W+B/a.shape[1]


def rhat(a):
    def stat(b):
        w, v = variance(normalized(split(b)))
        return np.sqrt(v/w) if w > 0 else np.nan
    values = np.array([stat(a), stat(abs(a-np.median(a)))])
    return float(np.nanmax(values)) if np.isfinite(values).any() else None


def ess(a):
    a = normalized(split(a))
    m, n = a.shape
    w, v = variance(a)
    if v <= 0:
        return None
    cen = a-a.mean(1, keepdims=True)
    f = np.fft.rfft(cen, n=2*n, axis=1)
    ac = np.fft.irfft(f*f.conj(), axis=1)[:, :n]/n
    rho = 1-(w-ac.mean(0))/v
    rho[0] = 1.
    pairs = rho[:2*(n//2)].reshape(-1, 2).sum(1)
    stop = np.flatnonzero(pairs <= 0)
    paired = pairs[:stop[0]] if len(stop) else pairs
    tau = max(1., -1+2*np.minimum.accumulate(paired).sum())
    return float(m*n/tau)


def compare(d, p, seed, stage, isolate_block=False):
    prob = integrate(d, p, 8, 129)["tau"]
    entropy = -(prob*np.log(np.maximum(prob, 1e-300))).sum(1)
    ids = np.argsort(entropy)[np.round(np.array([.1,.5,.9])*(d.n-1)).astype(int)]
    subset = d.take(ids)
    ref = integrate(subset, p, 12, 1781, moments=True)
    rows, traces = [], {}
    arms = [("prior", False, False), ("informed+block", True, True)]
    if isolate_block:
        arms.insert(1, ("conditional t", True, False))
    for name, informed, blocked in arms:
        start = perf_counter()
        kernel = Kernel(subset, p, informed, blocked)
        sims = [kernel.sample(np.random.default_rng(seed+c), 2048, burn=256)
                for c in range(4)]
        elapsed = perf_counter()-start
        u, rb, k, accept, switch, block = [np.stack(v) for v in zip(*(s[:6] for s in sims))]
        traces[name] = dict(probability=rb[:, 0, -1, :240].tolist(),
                            score=u[:, -1, :240, 0].tolist())
        for i in range(len(ids)):
            for estimator in ("rb", "raw", "score"):
                leader = int(np.argmax(ref["tau"][i]))
                a = (rb[:, leader, i] if estimator == "rb" else
                     (k[:, i] == leader).astype(float) if estimator == "raw" else u[:, i,:,0])
                target = (ref["tau"][i, leader] if estimator != "score" else
                          ref["tau"][i]@ref["mean"][i,:,0])
                e = ess(a)
                rows.append(dict(stage=stage, subject=int(ids[i]), entropy=float(entropy[ids[i]]),
                                 proposal=name, estimator=estimator, rhat=rhat(a), ess=e,
                                 ess_per_sec=e/elapsed if e else None,
                                 mcse=float(a.std(ddof=1)/np.sqrt(e)) if e else None,
                                 mean=float(a.mean()), reference=float(target),
                                 acceptance=float(accept[:,i].mean()), switches=float(switch[:,i].mean()),
                                 joint=float(block[:,i].mean()), time=elapsed))
    return dict(rows=rows, traces=traces)
