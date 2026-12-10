"""Metropolis-within-Gibbs MCEM with an independent ascent check."""
from dataclasses import dataclass
from time import perf_counter

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp

from model import (DF, integrate, logkernel, mode_geometry, Params, predictors, score,
                   t_kernel)


def categorical(logits, rng):
    return np.argmax(logits+rng.gumbel(size=logits.shape), axis=0)


class Kernel:
    def __init__(self, d, p, informed=True, blocked=True):
        self.d, self.p, self.informed = d, p, informed
        self.blocked = informed and blocked
        self.base, self.W = predictors(d, p)
        self.K, self.n, _, self.r = self.W.shape
        self.rows = np.arange(self.n)
        self.logpi = np.log(p.pi)[:, None]
        if informed:
            geometries = [mode_geometry(d, b, w) for b, w in zip(self.base, self.W)]
            self.mode = np.stack([v[0] for v in geometries])
            self.root = np.stack([v[1] for v in geometries])
            self.invroot = np.linalg.inv(self.root)
            self.logdet = np.log(np.diagonal(self.root, axis1=-2, axis2=-1)).sum(-1)
            e = np.stack([v[2] for v in geometries])
            self.label_proposal = (self.logpi + self.loglik(e)
                                   -.5*(self.mode**2).sum(-1)+self.logdet)

    def loglik(self, e):
        return (logkernel(self.d, e, self.d.y)*self.d.mask).sum(-1)

    def logits(self, u):
        return self.logpi+self.loglik(self.base+(self.W @ u[None, ..., None])[..., 0])

    def selected(self, k, u):
        return self.loglik(self.base[k, self.rows]+(self.W[k, self.rows] @ u[..., None])[..., 0])

    def draw(self, k, rng):
        u = rng.normal(size=(self.n, self.r))
        if self.informed:
            t = u*np.sqrt(DF/rng.chisquare(DF, (self.n, 1)))
            u = self.mode[k, self.rows]+(self.root[k, self.rows] @ t[..., None])[..., 0]
        return u

    def logratio_term(self, k, u, ll):
        if not self.informed:
            return ll  # Standard-normal prior cancels.
        tk = t_kernel(u, self.mode[k, self.rows], self.invroot[k, self.rows])
        return ll-.5*(u*u).sum(1)-tk+self.logdet[k, self.rows]

    def sample(self, rng, draws, burn=10, initial=None):
        if initial is None:
            u = rng.normal(size=(self.n, self.r))
        else:
            u = initial.copy()
        scores, labels, weights = [], [], []
        accepted, switches, block = (np.zeros(self.n) for _ in range(3))
        kold = np.full(self.n, -1)
        logits = self.logits(u)
        for s in range(draws+burn):
            k = categorical(logits, rng)
            candidate = self.draw(k, rng)
            lp = self.logratio_term(k, candidate, self.selected(k, candidate))
            old = self.logratio_term(k, u, logits[k, self.rows]-self.logpi[k, 0])
            yes = np.log(rng.random(self.n)) < lp-old
            u[yes] = candidate[yes]

            # Extra joint independence MH refresh for movement between label-score modes.
            if self.blocked:
                proposed = categorical(self.label_proposal, rng)
                cand = self.draw(proposed, rng)
                new = self.logratio_term(proposed, cand, self.selected(proposed, cand))
                old = np.where(yes, lp, old)
                adjustment = self.logpi[:, 0, None]-self.label_proposal
                refresh = (np.log(rng.random(self.n)) <
                           new+adjustment[proposed, self.rows]-old-adjustment[k, self.rows])
                k[refresh], u[refresh] = proposed[refresh], cand[refresh]
            else:
                refresh = np.zeros(self.n, dtype=bool)
            logits = self.logits(u)
            if s >= burn:
                scores.append(u.copy())
                # Terminal Gibbs step: the raw and RB summaries share each score draw.
                k = categorical(logits, rng)
                labels.append(k)
                weights.append(np.exp(logits-logsumexp(logits, axis=0)))
                accepted += yes
                switches += k != kold if s > burn else 0
                block += refresh
                kold = k.copy()
        return (np.stack(scores, axis=1), np.stack(weights, axis=2),
                np.stack(labels, axis=1), accepted/draws, switches/max(1, draws-1),
                block/draws, u)


def m_objective(d, u, w, beta, A, derivative=False):
    f = d.x @ beta
    v = d.z @ A
    e = f[:, None, :]+u @ v.swapaxes(-2, -1)
    y, mask = d.y[:, None, :], d.mask[:, None, :]
    val = (logkernel(d, e, y)*mask*w[..., None]).sum((0, 2))
    if not derivative:
        return val
    ds = score(d, e, y)*mask*w[..., None]
    grad_a = (d.z.swapaxes(-2, -1) @ (ds.swapaxes(-2, -1) @ u)).sum(0)
    grad_beta = np.einsum("it,itp->p", ds.sum(1), d.x, optimize=True)
    return val.sum(), np.r_[grad_beta, grad_a.ravel()]


def maximize(d, old, u, weights, steps):
    K, q, r = old.A.shape
    p = old.beta.shape[-1]
    proposed = Params(weights.mean(axis=(1, 2)), old.beta.copy(), old.A.copy())
    scale = d.mask.sum()*u.shape[1]
    gains = []
    for k in range(K):
        def objective(x):
            with np.errstate(over="ignore", invalid="ignore"):
                val, grad = m_objective(d, u, weights[k], x[:p],
                                        x[p:].reshape(q, r), derivative=True)
            if not np.isfinite(val) or not np.isfinite(grad).all():
                return 1e100, np.zeros_like(x)
            return -val/scale, -grad/scale

        init = np.r_[old.beta[k], old.A[k].ravel()]
        before = objective(init)[0]
        opt = minimize(objective, init, jac=True, method="L-BFGS-B",
                       options=dict(maxiter=steps, ftol=1e-12, gtol=1e-7))
        after = objective(opt.x)[0]
        if after <= before:
            proposed.beta[k], proposed.A[k] = opt.x[:p], opt.x[p:].reshape(q, r)
        gains.append(max(0., before-after))
    return proposed, gains


def q_delta(d, u, weights, old, new):
    vals = np.zeros(u.shape[1])
    for k in range(len(old.pi)):
        vals += m_objective(d, u, weights[k], new.beta[k], new.A[k])
        vals -= m_objective(d, u, weights[k], old.beta[k], old.A[k])
        vals += weights[k].sum(0)*np.log(new.pi[k]/old.pi[k])
    return vals


def batch_se(values, batch=4):
    b = len(values)//batch
    means = values[:b*batch].reshape(b, batch).mean(1)
    return float(means.std(ddof=1)/np.sqrt(b)) if b >= 2 else np.inf


@dataclass
class Budget:
    iterations: int = 30
    draws: int = 12
    cap: int = 48
    burn: int = 10
    steps: int = 5
    adaptive: bool = True
    rb: bool = True
    informed: bool = True


def fit(d, initial, seed, budget, checkpoints=False):
    rng = np.random.default_rng(seed)
    old = initial
    history = []
    total = 0
    draws = budget.draws
    status = "iteration limit"
    start = perf_counter()
    last = None
    trace = []
    if checkpoints:
        trace.append([0, integrate(d, old, power=8, seed=7711)["ll"]])
    for a in range(budget.iterations):
        kernel = Kernel(d, old, budget.informed)
        while True:
            u, weights, labels, acc, switches, block, last = kernel.sample(
                rng, draws, budget.burn, last)
            if not budget.rb:
                weights = (labels[None] == np.arange(kernel.K)[:, None, None]).astype(float)
            if np.min(weights.mean((1, 2))) < .002:
                status = "component collapse"
                break
            new, gains = maximize(d, old, u, weights, budget.steps)
            val, vw, vl, *_ = kernel.sample(rng, draws, 2*budget.burn)
            if not budget.rb:
                vw = (vl[None] == np.arange(kernel.K)[:, None, None]).astype(float)
            diff = q_delta(d, val, vw, old, new)
            gain, se = float(diff.mean()), batch_se(diff)
            total += (2*draws+3*budget.burn)*d.n
            dchange = float(np.max(np.linalg.norm(new.D-old.D, axis=(1, 2))/
                            np.maximum(np.linalg.norm(old.D, axis=(1, 2)), 1e-10)))
            accepted = (not budget.adaptive or gain > 1.645*se)
            history.append(dict(iteration=a+1, draws=draws, qgain=gain,
                                mcse=se, dchange=dchange, acceptance=float(acc.mean()),
                                switches=float(switches.mean()), joint=float(block.mean()),
                                sample_gain=sum(gains), accepted=accepted,
                                elapsed=perf_counter()-start))
            if accepted:
                old = new
                if checkpoints and (a+1) % 3 == 0:
                    trace.append([a+1, integrate(d, old, power=8, seed=7711)["ll"]])
                break
            if draws == budget.cap:
                status = "ascent unresolved"
                break
            draws = min(budget.cap, 2*draws)
        if status != "iteration limit":
            break
        if len(history) >= 3 and all(v["accepted"] and v["dchange"] < .015 and
                                     0 < v["qgain"]/d.n < .005 for v in history[-3:]):
            status = "stable candidate"
            break

    reference = integrate(d, old, power=8, seed=7711, gradient=True)
    stable = status == "stable candidate"
    certified = bool(stable and len(history) >= 3 and reference["stationarity"] < .005
                     and all(v["dchange"] < .025 and abs(v["qgain"])/d.n < .005
                             for v in history[-3:]))
    if checkpoints:
        trace.append([sum(h["accepted"] for h in history), reference["ll"]])
    return old, dict(trace=trace, status=status, converged=certified, history=history,
                     total_samples=total, runtime=perf_counter()-start,
                     likelihood=reference["ll"], stationarity=reference["stationarity"])
