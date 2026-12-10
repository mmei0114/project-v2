"""Numerical and algebraic checks for expanded MCEM and its likelihood audit."""
import json
from pathlib import Path

import numpy as np

from adaptive_mcem import delta
from convergence_experiment import data
from convergence_reference import Rule, Chart, m_step, reduce, residuals
from mcem import Kernel, q_delta
from model import Params, initialize, integrate, simulate


def main():
    rng = np.random.default_rng(27001)
    d,_,_ = simulate(9032,n=36,T=24,q=6)
    p = initialize(d,4,2,5909)
    K,q,r = p.A.shape
    k = Kernel(d,p)
    u,w,*_ = k.sample(rng,48,burn=60)
    prop,psi,m = m_step(d,p,[u]*K,w,40,px=True)
    v = reduce(prop,psi)
    exact = prop.A@psi@prop.A.swapaxes(1,2)
    np.testing.assert_allclose(v.D,exact,atol=1e-13)
    identity = np.broadcast_to(np.eye(r),(K,r,r))
    old_delta = q_delta(d,u,w,p,prop)
    new_delta = delta(d,u,w,p,prop,identity)
    np.testing.assert_allclose(old_delta,new_delta,atol=2e-11)
    q_px = delta(d,u,w,p,prop,psi)
    analytic_gain = -.5*sum(w[k].sum()*(np.linalg.slogdet(a)[1]+r-np.trace(a))
                            for k,a in enumerate(psi))/u.shape[1]
    np.testing.assert_allclose((q_px-new_delta).mean(),analytic_gain,atol=1e-10)
    assert analytic_gain>=0
    phi_marginal = []
    for k in range(K):
        C = np.linalg.cholesky(psi[k])
        z = rng.normal(size=(d.n,r))
        raw_eta = (d.z@prop.A[k] @ (z@C.T)[...,None])[...,0]
        red_eta = (d.z@v.A[k] @ z[...,None])[...,0]
        phi_marginal.append(float(abs(raw_eta-red_eta).max()))
    assert max(phi_marginal)<1e-12
    opt = Chart(p)
    rule = Rule(d,opt.decode(opt.initial),9,177)
    ans = rule.evaluate(opt.decode(opt.initial),derivative=True)
    y = rng.normal(size=opt.initial.size)
    y /= np.linalg.norm(y)
    h = 1e-5
    ff = (rule.evaluate(opt.decode(opt.initial+h*y))["ll"]-
          rule.evaluate(opt.decode(opt.initial-h*y))["ll"])/(2*h)
    err = abs(ff-opt.grad(ans)@y)
    assert err<2e-7
    np.testing.assert_allclose(Rule(d,p,9,177).evaluate(p)["ll"],integrate(d,p,9,177)["ll"],
                               atol=1e-10)
    row,full,_,_,archived = data(0,0)
    sub = full.take(np.array([11,37,53,89,121,198,263,344]))
    root = np.array([np.linalg.qr(rng.normal(size=(4,4)))[0] for _ in range(K)])
    rotated = Params(archived.pi,archived.beta,archived.A@root)
    np.testing.assert_allclose(archived.D,rotated.D,atol=1e-13)
    tests = []
    for order in [5,7,9,11]:
        a = Rule(sub,archived,0,0,hermite=order).evaluate(archived,derivative=True)
        b = Rule(sub,rotated,0,0,hermite=order).evaluate(rotated,derivative=True)
        tests.append(dict(order=order,ll=a["ll"],rotated_ll=b["ll"],
                          rotation_gradient=residuals(sub,archived,a)["rotation"],
                          max_membership_rotation_error=float(abs(a["tau"]-b["tau"]).max())))
    last = Rule(sub,archived,0,0,hermite=11).evaluate(archived)
    independent = Rule(sub,archived,14,27391).evaluate(archived)
    stats = dict(px_covariance_error=float(abs(v.D-exact).max()),
                 px_predictor_error=max(phi_marginal),normal_block_gain=float(analytic_gain),
                 max_identity_delta_error=float(abs(old_delta-new_delta).max()),
                 frozen_gradient_error=float(err),loading_rotation_change=float(
                    np.linalg.norm(rotated.A-archived.A)),gh=tests,
                 final_gh_qmc_ll_difference=abs(last["ll"]-independent["ll"]),
                 final_gh_qmc_membership_mae=float(abs(last["tau"]-independent["tau"]).mean()))
    Path("results/convergence/validation.json").write_text(json.dumps(stats,indent=2)+"\n")
    print(json.dumps(stats,indent=2))


if __name__=="__main__":
    main()
