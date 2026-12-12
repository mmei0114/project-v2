"""Targeted Poisson integral accuracy audit under the frozen model."""
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from scipy.special import roots_hermitenorm, ndtri, chdtri, gammaln, logsumexp

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"period3-final-extension"))
from common import read, write
from designs import ORACLE, paired, prior
from integrals import rule
from model import DF, constants, logkernel, predictors
from scipy.stats import qmc

OUT=Path("results/period3-final-count-recovery/diagnostics")


def evaluate(d,p,seed,kind,level):
    start=perf_counter()
    r=p.A.shape[-1]
    if kind=="GH":
        nodes,masses=roots_hermitenorm(level)
        ix=np.indices((level,)*r).reshape(r,-1).T
        t=nodes[ix]
        c=np.log(masses[ix]).sum(1)+.5*(t*t).sum(1)
    else:
        s=qmc.Sobol(r+1,scramble=True,seed=seed).random_base2(level)
        s=np.clip(s,1e-14,1-1e-14)
        t=ndtri(s[:,:r])*np.sqrt(DF/chdtri(DF,s[:,r:]))
        c=-gammaln((DF+r)/2)+gammaln(DF/2)+r/2*np.log(DF*np.pi)
        c=c+.5*(DF+r)*np.log1p((t*t).sum(-1)/DF)-np.log(len(t))
    obj=rule(d,p,t,c)
    per=np.empty(d.n)
    tau=np.empty((d.n,len(p.pi)))
    ess=np.empty_like(tau)
    batch=max(1,min(8,1_000_000//(len(t)*d.y.shape[1])))
    for i in range(0,d.n,batch):
        ix=slice(i,i+batch)
        ds=d.take(ix)
        b,W=predictors(ds,p)
        l=[]
        with np.errstate(over="ignore"):
            for k in range(len(p.pi)):
                eta=b[k,:,None,:]+obj.u[k][ix] @ W[k].swapaxes(-2,-1)
                lw=(logkernel(ds,eta,ds.y[:,None,:])*ds.mask[:,None,:]).sum(-1)+obj.offset[k][ix]
                normal=logsumexp(lw,axis=1)
                ess[ix,k]=np.exp(2*normal-logsumexp(2*lw,axis=1))
                l.append(normal+np.log(p.pi[k]))
        marginal=logsumexp(l,axis=0)
        per[ix]=marginal+constants(ds)
        tau[ix]=np.exp(np.asarray(l).T-marginal[:,None])
    return dict(ll=float(per.sum()),tau=tau,per=per,ess=ess,seconds=perf_counter()-start,
                method=kind,level=level,points=len(t),seed=seed)


def logcompare(d,a,b):
    check=prior.easy.prior.check(d,a,b,ORACLE)
    dv=abs(a["per"]-b["per"])
    x=np.argsort(dv)[-8:][::-1]
    return check|dict(worst_subjects=[dict(i=int(i),log_mass_error=float(dv[i]),max_count=int(d.y[i].max()),
                        posterior_max_error=float(abs(a["tau"][i]-b["tau"][i]).max())) for i in x],
                        ess_min=float(min(a["ess"].min(),b["ess"].min())))


def run(split, extra=False):
    job=read(Path("results/period3-final-extension/tasks/sensitivity-poisson-0036/job.json"))
    data,_,target=paired(job)
    d=data[split][0]
    results=[]
    levels=(("GH",23,0),("GH",25,0),("RQMC",17,193),("RQMC",17,1187)) if extra else (
            ("GH",17,0),("GH",19,0),("GH",21,0),("RQMC",16,193),("RQMC",16,1187))
    stem=f"poisson-oracle-{split}"+("-extended" if extra else "")
    for kind,level,offset in levels:
        e=evaluate(d,target,job["seeds"][split]+offset,kind,level)
        results.append(e)
        report=dict(settings=ORACLE["precision"],runs=[{k:v for k,v in a.items() if k not in ("tau","per","ess")} for a in results],
                    comparisons={f"{a['method']}{a['level']}_{i}-{b['method']}{b['level']}_{j}":logcompare(d,a,b)
                                 for i,a in enumerate(results) for j,b in enumerate(results) if i>j})
        write(OUT/f"{stem}.json",report)
    np.savez_compressed(OUT/f"{stem}.npz",ll=[v["per"] for v in results],
                        posterior=[v["tau"] for v in results],ess=[v["ess"] for v in results])


if __name__=="__main__":
    run(sys.argv[1],"--extended" in sys.argv)
