"""Paired optimizer and derivative audit at initial and archived estimated states."""
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"period3-final-extension"))
from common import read, write
from designs import paired
import adaptive_mcem as em
from convergence_reference import Chart, Rule, m_step as frozen, reduce
from joint_information import louis, check_difference
from model import predictors, mode_geometry, score
from mcem import Kernel
from weighted import m_step, class_objective

ROOT=Path("results/period3-final-count-recovery")
OLD=Path("results/period3-final-extension/tasks")


def run(family, extra=False):
    case=OLD/f"sensitivity-{family}-0036"
    job=read(case/"job.json")
    data, _, _=paired(job)
    d=data["train"][0]
    initial=em.fitted(read(case/"initial.json"))
    saved=em.fitted(read(case/"checkpoint-fit.json")["p"])
    out={}
    anchors=[("initial",initial)] if extra else [("initial",initial),("archived_terminal",saved)]
    for label,p in anchors:
        probes=[]
        for b,W in zip(*predictors(d,p)):
            u,root,eta=mode_geometry(d,b,W)
            residual=(W.swapaxes(1,2) @ (score(d,eta,d.y)*d.mask)[...,None])[...,0]-u
            probes.append(dict(max=float(abs(residual).max()),quantiles=np.quantile(abs(residual).max(1),[.5,.95,.99,1]).tolist(),
                               max_root_condition=float(np.linalg.cond(root).max())))
        u,w,acc=em.bank(Kernel(d,p),np.random.SeedSequence(job["seeds"]["fit"]),16,20,4)
        objectives=[]
        for k in range(4):
            fn=class_objective(d,u,w[k],d.mask.sum()*w[k].sum()/d.n)
            x=np.r_[p.beta[k],p.A[k].ravel()]
            v=np.random.default_rng(k).normal(size=x.size)
            v/=np.linalg.norm(v)
            eta,g,H=fn(x,2)
            eps=3e-5
            a,ga,_=fn(x+eps*v); b,gb,_=fn(x-eps*v)
            objectives.append(dict(gradient_error=float(abs((a-b)/(2*eps)-g@v)),
                                   hessian_error=float(np.linalg.norm((ga-gb)/(2*eps)-H@v,np.inf)),
                                   hessian_condition=float(np.linalg.cond(H))))
        opts={}
        options=[("curvature",m_step,120)] if extra else [("frozen",frozen,45),("curvature",m_step,45)]
        for method, opt, steps in options:
            start=perf_counter()
            r,psi,info=opt(d,p,[u]*len(w),w,steps,True,2e-6)
            val=reduce(r,psi)
            np.testing.assert_allclose(val.D,r.A @ psi @ r.A.swapaxes(-2,-1),atol=2e-10,rtol=1e-12)
            opts[method]=info|dict(runtime=perf_counter()-start,minimum_loading_sv=float(np.linalg.svd(val.A,compute_uv=False).min()))
        subset=d.take(np.unique(np.r_[np.arange(8),np.argsort(d.y.max(1))[-12:]]))
        chart=Chart(p)
        est=chart.decode(chart.initial)
        rule=Rule(subset,est,0,0,hermite=5)
        _,g,complete,missing=louis(subset,est,chart,rule)
        diff=check_difference(est,chart,rule,g,complete-missing,2718)
        out[label]=dict(posterior_mode=probes,acceptance=acc.tolist(),weighted_finite_differences=objectives,
                        observed_finite_differences=diff,comparisons=opts)
        label="local-extended" if extra else "local"
        write(ROOT/"diagnostics"/f"{family}-{label}.json",out)


if __name__=="__main__":
    run(sys.argv[1],"--extended" in sys.argv)
