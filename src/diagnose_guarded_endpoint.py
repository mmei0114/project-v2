"""Post-fit block probes for endpoints rejected by the numerical reference gap."""
import argparse
import json
from time import perf_counter

import numpy as np

from adaptive_mcem import bank, delta, diagnostics, fitted
from convergence_reference import Rule, aligned, cov_change, m_step, reduce, residuals
from guarded_validation import CONFIG, ROOT, Precision, history
from model import Params, simulate
from study import atomic_json


def probe(rep, cfg):
    fit = json.loads((ROOT/f"pxsquare-{rep:02d}.json").read_text())
    if fit["diagnosis"]["certified"]:
        raise ValueError("The block probe is reserved for endpoints that failed certification.")
    opts = history(rep,"main")["settings"].copy()
    del opts["r"], opts["K"]
    d, _, _ = simulate(fit["data_seed"],**opts)
    p = fitted(fit["p"])
    ref = aligned(p,fitted(fit["reference_p"]))
    policy = Precision(d,cfg)
    points = {
        "mixing": Params(ref.pi,p.beta,p.A),
        "fixed": Params(p.pi,ref.beta,p.A),
        "covariance": Params(p.pi,p.beta,ref.A),
        "fixed_and_mixing": Params(ref.pi,ref.beta,p.A),
        "all": ref,
    }
    output = {}
    for order in (7,9):
        base = policy.hermite(p,order,True)
        terminal = {k:policy.hermite(a,order)["ll"]-base["ll"] for k,a in points.items()}
        output[str(order)] = dict(base=base["ll"],gains=terminal,
           evaluated_score=residuals(d,p,base),
           projected_score={"mixing":float(base["logits"] @ np.log(ref.pi/p.pi)),
                            "fixed":float(np.sum(base["beta"]*(ref.beta-p.beta))),
                            "covariance":float(np.sum(base["A"]*(ref.A-p.A)))})
    blocks = dict(rep=rep,method=fit["method"],data_seed=fit["data_seed"],
                  protocol_sha256=fit["protocol_sha256"],covariance_movement=cov_change(p,ref),
                  covariance_movement_by_class=(np.linalg.norm(ref.D-p.D,axis=(1,2))/
                                                np.linalg.norm(p.D,axis=(1,2))).tolist(),
                  mixing_max=float(np.max(abs(ref.pi-p.pi))),
                  fixed_max=float(np.linalg.norm(ref.beta-p.beta,axis=1).max()),
                  conditional_path=output)
    atomic_json(ROOT/f"posthoc-blocks-{rep:02d}.json",blocks)
    print(json.dumps(blocks))


def sampling_probe(rep, cfg):
    """Compare one base update at common state and nested sampling budgets."""
    fit = json.loads((ROOT/f"pxsquare-{rep:02d}.json").read_text())
    opts = history(rep,"main")["settings"].copy()
    del opts["r"], opts["K"]
    d, _, _ = simulate(fit["data_seed"],**opts)
    p = fitted(fit["p"])
    policy = Precision(d,cfg)
    size = (16,64,256)
    seed = fit["seed"] + 640023
    source = np.random.SeedSequence(seed)
    kernel = policy.kernel(d,p)
    C = cfg["draws"]["chains"]
    u,w,_ = bank(kernel,source,size[-1],40,C)
    v,wv,_ = bank(kernel,source,size[-1],80,C)
    result = []
    for draws in size:
        keep = (np.arange(C)[:,None]*size[-1]+np.arange(draws)).ravel()
        train = u[:,keep]
        t0 = perf_counter()
        raw,psi,mstat = m_step(d,p,[train]*len(p.pi),w[:,:,keep],45,True,
                                cfg["thresholds"]["m_step_score_per_visit"],policy.weighted)
        candidate = aligned(p,reduce(raw,psi))
        gain = delta(d,v,wv,p,raw,psi)
        result.append(dict(draws_per_chain=draws,
                           covariance_movement=cov_change(p,candidate),
                           numerical_move=policy.audit_move(p,candidate),
                           validation=diagnostics(v,wv,C,gain)["q_gain"],
                           residual=mstat["residual"],seconds=perf_counter()-t0))
    t0 = perf_counter()
    order = 7
    rule = Rule(d,p,0,0,hermite=order,mass_reducer=policy.mass)
    prev = rule.evaluate(p,posterior=True)
    raw,psi,mstat = m_step(d,p,rule.u,prev["weights"],45,True,
                           cfg["thresholds"]["m_step_score_per_visit"],policy.weighted)
    candidate = aligned(p,reduce(raw,psi))
    exact = dict(hermite_order=order,covariance_movement=cov_change(p,candidate),
                 numerical_move=policy.audit_move(p,candidate),residual=mstat["residual"],
                 seconds=perf_counter()-t0)
    result = dict(rep=rep,seed=seed,protocol_sha256=fit["protocol_sha256"],mc=result,
                  deterministic=exact,sampling_validation_per_chain=size[-1])
    atomic_json(ROOT/f"posthoc-sampling-{rep:02d}.json",result)
    print(json.dumps(result))


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("rep",type=int)
    parser.add_argument("--sampling",action="store_true")
    a = parser.parse_args()
    (sampling_probe if a.sampling else probe)(a.rep,json.loads(CONFIG.read_text()))
