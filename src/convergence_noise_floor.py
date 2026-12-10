"""Measure stochastic M-step motion at an independently optimized interior fit."""
import json
from pathlib import Path

import numpy as np

from adaptive_mcem import bank, delta, long_run_se
from convergence_experiment import OUT, data
from convergence_reference import Rule, cov_change, m_step, reduce
from mcem import Kernel
from model import Params
from study import atomic_json


def main():
    rep = 1
    row,d,_,_,_ = data(rep,0)
    entry = json.loads((OUT/f"ghref-{rep}-0.json").read_text())
    p = Params(*[np.array(entry["p"][key]) for key in ("pi","beta","A")])
    kernel = Kernel(d,p)
    C, M = 4,256
    u,w,_ = bank(kernel,np.random.SeedSequence(173019),M,48,C)
    v,b,_ = bank(kernel,np.random.SeedSequence(184293),128,64,C)
    u = u.reshape(d.n,C,M,-1)
    w = w.reshape(len(p.pi),d.n,C,M)
    q0 = Rule(d,p,0,0,hermite=7).evaluate(p)["ll"]
    out = []
    for m in (16,64,256):
        a = u[:,:,:m,:].reshape(d.n,C*m,-1)
        b0 = w[:,:,:,:m].reshape(len(p.pi),d.n,C*m)
        raw,psi,info = m_step(d,p,[a]*len(p.pi),b0,45,px=True)
        for name,S in [("ordinary",np.tile(np.eye(p.A.shape[-1]),(len(p.pi),1,1))),("PX",psi)]:
            est = reduce(raw,S)
            qs = delta(d,v,b,p,raw,S).reshape(C,-1)
            q1 = Rule(d,est,0,0,hermite=7).evaluate(est)["ll"]
            out.append(dict(method=name,M=m,C=C,observed_delta=q1-q0,
                    delta_D=cov_change(p,est),q_est=float(qs.mean()),q_mcse=long_run_se(qs),
                    mstep_residual=info["residual"],psi_eig=info["psi_eig"]))
    atomic_json(OUT/"noise-floor.json",dict(rep=rep,seed_data=row["seeds"]["data"],
                                            ref_ll=q0,rows=out))


if __name__=="__main__":
    main()
