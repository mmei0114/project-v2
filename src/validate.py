"""Deterministic numerical checks and a small independent quadrature benchmark."""
import json
from pathlib import Path

import numpy as np
from scipy.special import logsumexp, roots_hermitenorm
from scipy.stats import bernoulli, poisson, nbinom
from scipy.optimize import linear_sum_assignment

from model import (constants, curvature, expit, initialize, integrate, loadings,
                   logkernel, predictors, Params, score, simulate)
from mcem import Kernel, m_objective, maximize


def validate():
    rng = np.random.default_rng(81)
    errors = {}
    for family in ("binary", "poisson", "nb"):
        d, _, p = simulate(44, 16, 24, 6, family=family)
        e = rng.normal(size=d.y.shape)
        f = (bernoulli.logpmf(d.y, expit(e)) if family == "binary" else
             poisson.logpmf(d.y, np.exp(e)) if family == "poisson" else
             nbinom.logpmf(d.y, d.size, expit(np.log(d.size)-e)))
        ell = logkernel(d, e, d.y)
        err = np.max(np.abs(f.sum(1)-ell.sum(1)-constants(d)))
        assert err < 1e-8
        h = 1e-5
        g_err = np.max(np.abs((logkernel(d, e+h, d.y)-logkernel(d, e-h, d.y))/(2*h)
                              -score(d, e, d.y)))
        h_err = np.max(np.abs((score(d, e+h, d.y)-score(d, e-h, d.y))/(2*h)
                              +curvature(d, e, d.y)))
        assert max(g_err, h_err) < 1e-6
        init = initialize(d, 4, 2, 37)
        kernel = Kernel(d, init)
        u, w, _, *_ = kernel.sample(rng, 24)
        assert np.max(abs(w.sum(0)-1.)) < 1e-12
        _, g = m_objective(d, u, w[0], init.beta[0], init.A[0], True)
        direction = rng.normal(size=len(g))
        vec = np.r_[init.beta[0], init.A[0].ravel()]
        def along(s):
            v = vec+s*direction
            return m_objective(d, u, w[0], v[:8], v[8:].reshape(6, 2)).sum()
        grad_err = abs((along(h)-along(-h))/(2*h)-direction@g)
        assert grad_err < 1e-4
        new, improvement = maximize(d, init, u, w, 6)
        assert sum(improvement) > 0
        assert np.min(np.linalg.eigvalsh(new.D)) > -1e-10
        assert np.all(np.linalg.matrix_rank(new.D) == 2)
        errors[family] = dict(logmass_error=float(err), score_error=float(g_err),
                              curvature_error=float(h_err), weighted_gradient_error=float(grad_err),
                              Mstep_gain_per_visit=float(sum(improvement)))

    d, labels, full = simulate(44, 16, 24, 6)
    p = Params(full.pi, full.beta, loadings(full.D, 2))
    d = d.take([0, 1, 2])
    base, W = predictors(d, p)
    gh, mass = roots_hermitenorm(60)
    g = np.stack(np.meshgrid(gh, gh), axis=-1).reshape(-1, 2)
    weight = np.outer(mass, mass).ravel()/(2*np.pi)
    eta = base[:, :, None, :]+g @ W.swapaxes(-2, -1)
    ll = logkernel(d, eta, d.y[:, None, :]).sum(-1)
    with np.errstate(divide="ignore"):
        weighted = ll+np.log(weight)
    norm = logsumexp(weighted, axis=-1)
    moments = np.exp(weighted-norm[..., None]) @ g
    logits = norm.T+np.log(p.pi)
    true_tau = np.exp(logits-logsumexp(logits, axis=1, keepdims=True))
    ref = integrate(d, p, 13, 889, moments=True)
    assert np.max(abs(ref["logm"]-norm.T)) < .005
    assert np.max(abs(ref["mean"]-moments.transpose(1, 0, 2))) < .02
    kernel = Kernel(d, p)
    u, rb, k, accept, *_ = kernel.sample(np.random.default_rng(87), 10000, burn=200)
    mean = (rb.transpose(1, 0, 2) @ u)/rb.transpose(1, 0, 2).sum(2)[..., None]
    rb_err = np.max(abs(rb.mean(2).T-true_tau))
    # The largest moment error can belong to a probability-negligible class.
    mean_err = np.max(abs(mean-moments.transpose(1, 0, 2))[true_tau > .10])
    assert rb_err < .03 and mean_err < .08
    # Direct detailed balance checks for conditional and blocked proposals.
    u0, u1 = rng.normal(size=(2, d.n, 2))
    k0, k1 = np.array([0, 1, 2]), np.array([2, 0, 3])
    i = np.arange(d.n)
    def target(k, u):
        return kernel.logpi[k, 0]+kernel.selected(k, u)-.5*(u*u).sum(1)
    def proposal(k, u):
        from mcem import t_kernel
        return (kernel.label_proposal[k, i]+t_kernel(u, kernel.mode[k, i],
                kernel.invroot[k, i])-kernel.logdet[k, i])
    fwd = target(k1, u1)-target(k0, u0)+proposal(k0, u0)-proposal(k1, u1)
    implemented = (kernel.logratio_term(k1, u1, kernel.selected(k1, u1))
                   -kernel.logratio_term(k0, u0, kernel.selected(k0, u0))
                   +kernel.logpi[k1, 0]-kernel.logpi[k0, 0]
                   -kernel.label_proposal[k1, i]+kernel.label_proposal[k0, i])
    assert np.allclose(fwd, implemented)
    prior = Kernel(d, p, False)
    assert np.allclose(prior.logratio_term(k0, u1, prior.selected(k0, u1))
                       -prior.logratio_term(k0, u0, prior.selected(k0, u0)),
                       prior.selected(k0, u1)-prior.selected(k0, u0))
    assert np.allclose(target(k0, u0)+proposal(k1, u1)+np.minimum(0, fwd),
                       target(k1, u1)+proposal(k0, u0)+np.minimum(0, -fwd))
    perm = np.array([2, 0, 3, 1])
    mat = np.zeros((4, 4))
    np.add.at(mat, (labels, perm[labels]), 1)
    rows, cols = linear_sum_assignment(-mat)
    assert np.array_equal(cols, perm[rows])
    d1, y1, p1 = simulate(42)
    d2, y2, p2 = simulate(42)
    assert np.array_equal(d1.y, d2.y) and np.array_equal(y1, y2)
    assert np.array_equal(p1.A, p2.A)
    c = d1.z[0] @ p1.D @ d1.z[0].T
    assert np.max(abs(np.diag(c[0]-c[1]))) < 1e-12
    assert np.linalg.eigvalsh(p1.D).min() > 0 and np.linalg.norm(c[0]-c[1]) > 1
    errors["quadrature"] = dict(gh_nodes_per_axis=60, qmc_points=8192, draws=10000,
                               qmc_log_mass_max_error=float(np.max(abs(ref["logm"]-norm.T))),
                               qmc_mean_max_error=float(np.max(abs(ref["mean"]-moments.transpose(1,0,2)))),
                               rb_probability_max_error=float(rb_err),
                               posterior_mean_max_error=float(mean_err),
                               acceptance=float(accept.mean()))
    Path("results/validation.json").write_text(json.dumps(errors, indent=2)+"\n")
    print(json.dumps(errors, indent=2))


if __name__ == "__main__":
    validate()
