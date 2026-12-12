"""Poisson Q-difference with log-scale weighted rates and explicit rejected overflows."""
from pathlib import Path

import numpy as np

from adaptive_mcem import delta as original_delta


class UnrepresentableQ(ArithmeticError):
    def __init__(self, diagnostics):
        super().__init__("Poisson candidate Q loss exceeds floating point representation.")
        self.diagnostics=diagnostics


def delta(d,u,w,old,raw,psi):
    if d.family!="poisson":
        return original_delta(d,u,w,old,raw,psi)
    diff=np.zeros(u.shape[1])
    for k in range(len(old.pi)):
        L=np.linalg.cholesky(psi[k])
        logdet=2*np.log(L.diagonal()).sum()
        base=d.x@old.beta[k]
        W0=(d.z@old.A[k]).swapaxes(-2,-1)
        mean=d.x@raw.beta[k]
        W1=(d.z@raw.A[k]).swapaxes(-2,-1)
        for j in range(0,u.shape[1],32):
            ix=slice(j,j+32)
            U=u[:,ix]
            e0=base[:,None,:]+U@W0
            e1=mean[:,None,:]+U@W1
            weight=w[k,:,ix]
            allowed=(weight[:,:,None]>0)&d.mask[:,None,:]
            logw=np.full(weight.shape,-np.inf)
            np.log(weight,out=logw,where=weight>0)
            with np.errstate(over="ignore",invalid="ignore"):
                a=np.exp(np.where(allowed,logw[:,:,None]+e0,-np.inf))
                b=np.exp(np.where(allowed,logw[:,:,None]+e1,-np.inf))
                terminal=float(b.max())
                if not np.isfinite(terminal) or not np.isfinite(b.sum()):
                    raise UnrepresentableQ(dict(component=k, sample_start=j, max_candidate_eta=float(e1[allowed].max()),
                        max_anchor_eta=float(e0[allowed].max()),positive_weight_entries=int(allowed.sum())))
            linear=(np.where(allowed,d.y[:,None,:]*(e1-e0),0.)*weight[:,:,None]).sum(-1)
            z=U@np.linalg.inv(L).T
            prior=-.5*(logdet+(z*z).sum(-1)-(U*U).sum(-1))
            diff[ix]+=(linear+(a-b).sum(-1)+(prior+np.log(raw.pi[k]/old.pi[k]))*weight).sum(0)
    if not np.isfinite(diff).all() or abs(diff).max()>1e145:
        raise UnrepresentableQ(dict(reason="Aggregated Poisson Q difference exceeded representable range."))
    return diff


def adaptive_with_overflow_handling(m_step):
    """Keep the same M-step gate and require an independent observed ascent check."""
    path=Path("src/adaptive_mcem.py")
    src=path.read_text()
    token="            diff = delta(d,v,wv,p,candidate,psi)\n"
    if src.count(token)!=1:
        raise RuntimeError("The frozen adaptive kernel no longer matches the reviewed adapter.")
    new='''            overflow = None
            try:
                diff = delta(d,v,wv,p,candidate,psi)
            except UnrepresentableQ as err:
                overflow = err.diagnostics
                if not check_valid:
                    write(dict(kind="poisson_q_overflow",iteration=a+1,look=look,accepted=False,**overflow))
                    if draws == bc["max_per_chain"]:
                        status = "M-step or rank check failed after unrepresentable Poisson Q"
                        break
                    draws = min(bc["max_per_chain"],2*draws)
                    continue
'''
    src=src.replace(token,new,1)
    src=src.replace("gain = float(diff.mean())","gain = float(diff.mean()) if overflow is None else 0.",1)
    src=src.replace("se = long_run_se(diff.reshape(C,-1))","se = long_run_se(diff.reshape(C,-1)) if overflow is None else 0.",1)
    src=src.replace('route = "Q" if check_valid and gain>z*se else None',
                    'route = "Q" if check_valid and overflow is None and gain>z*se else None',1)
    src=src.replace("qs = diagnostics(v,wv,C,diff)","qs = diagnostics(v,wv,C,diff if overflow is None else None)\n"
                    '            if overflow is not None: qs["q_gain"]=dict(rhat=None,ess=None,mcse=None,mean=None)',1)
    src=src.replace("diagnostics=qs,train_accept", "q_unrepresentable=overflow,diagnostics=qs,train_accept",1)
    src=src.replace('            attempts.append(row)\n','''            if overflow is not None:
                for field in ("q_gain","mcse","q_lower","q_upper"):
                    row[field] = None
            attempts.append(row)
''',1)
    src=src.replace('all(abs(x["q_gain"])+x["critical"]*x["mcse"] <',
                    'all(x["q_gain"] is not None and abs(x["q_gain"])+x["critical"]*x["mcse"] <',1)
    scope={}
    exec(compile(src,str(path),"exec"),scope)
    scope.update(delta=delta,m_step=m_step,UnrepresentableQ=UnrepresentableQ)
    return scope["adaptive_fit"]
