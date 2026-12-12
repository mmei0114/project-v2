"""Archived streaming importance quadrature with the correct response kernel."""
from time import perf_counter
import numpy as np
from scipy.special import chdtri, gammaln, ndtri
from scipy.stats import qmc

from designs import dense, prior
from model import DF, mode_geometry, predictors


def rule(d,p,t,correction):
    obj=dense.Rule.__new__(dense.Rule)
    obj.d=d
    obj.mass_reducer=dense.binary_mass if d.family=="binary" else None
    obj.M=len(t)
    obj.batch=max(1,min(80,1_000_000//(obj.M*d.y.shape[1])))
    obj.u,obj.offset=[],[]
    for b,w in zip(*predictors(d,p)):
        mode,root,_=mode_geometry(d,b,w)
        nodes=dense.LazyNodes(t,correction,mode,root,t.shape[1])
        obj.u.append(dense.LazyView(nodes,1))
        obj.offset.append(dense.LazyView(nodes,2))
    return obj


def rqmc(d,p,power,seed):
    if d.family=="binary":
        return dense.rqmc(d,p,power,seed)
    begin=perf_counter()
    r=p.A.shape[-1]
    s=np.clip(qmc.Sobol(r+1,scramble=True,seed=seed).random_base2(power),1e-14,1-1e-14)
    t=ndtri(s[:,:r])*np.sqrt(DF/chdtri(DF,s[:,r:]))
    c=-gammaln((DF+r)/2)+gammaln(DF/2)+r/2*np.log(DF*np.pi)
    c=c+.5*(DF+r)*np.log1p((t*t).sum(-1)/DF)-np.log(len(t))
    out=rule(d,p,t,c).evaluate(p)
    out["log"]=dict(power=power,seed=seed,ll=out["ll"],min_ess=float(out["ess"].min()),seconds=perf_counter()-begin)
    return out


def hermite(d,p,order):
    from scipy.special import roots_hermitenorm
    nodes,masses=roots_hermitenorm(order)
    indices=np.indices((order,)*p.A.shape[-1]).reshape(p.A.shape[-1],-1).T
    t=nodes[indices]
    return rule(d,p,t,np.log(masses[indices]).sum(1)+.5*(t*t).sum(1)).evaluate(p)


def oracle(d,p,seed,plan,log,name,powers=None,wall=None):
    if name=="pca":
        if d.family=="binary":
            val,audit=dense.pca_oracle(d,p,seed,plan,log)
            if not audit["passed"]:
                val,audit=prior.fallback(d,p,seed,plan,name,audit,log)
            return val,audit
        history=[]
        for a,b in [(9,11),*plan["oracle_hermite_fallback_pairs"]]:
            low,high=hermite(d,p,a),hermite(d,p,b)
            agreement=prior.easy.prior.check(d,high,low,plan)
            for power in (13,14,15,16,17,18):
                independent=rqmc(d,p,power,seed+811+power)
                checks=dict(hermite=agreement,rqmc=prior.easy.prior.check(d,high,independent,plan))
                row=dict(orders=[a,b],runs=[independent["log"]],checks=checks)
                log(row)
                history.append(row)
                if all(c["passed"] for c in checks.values()):
                    return high,dict(passed=True,history=history)
                if not agreement["passed"]:
                    break
        return high,dict(passed=False,history=history)
    start=perf_counter()
    last=None
    history=[]
    for power in powers or [*plan["rqmc_powers"]["full"],*plan["oracle_rqmc_fallback_powers"]]:
        if last is not None and wall is not None:
            projected=4*max(x["seconds"] for x in history[-1]["runs"])
            if perf_counter()-start+projected>wall:
                return last,dict(passed=False,history=history,reason="predeclared rank-8 runtime budget")
        pair=[rqmc(d,p,power,seed+101*power+j) for j in (0,1)]
        val={k:np.mean([a[k] for a in pair],axis=0) for k in ("tau","ll")}
        checks=dict(independent=prior.easy.prior.check(d,*pair,plan))
        if last is not None:
            checks["previous_budget"]=prior.easy.prior.check(d,val,last,plan)
        row=dict(power=power,runs=[z["log"] for z in pair],checks=checks)
        history.append(row)
        log(row)
        if last is not None and all(c["passed"] for c in checks.values()):
            return val,dict(passed=True,history=history)
        last=val
    return val,dict(passed=False,history=history,reason="integration budget exhausted")
