"""Archived VB objective with additional gradient and prediction diagnostics."""
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from scipy.special import logsumexp

from common import CONF, npz, read, source, task_path, write
from designs import FIT, PILOT, dense, easy, paired
from mle import metrics
from model import Params, initialize, integrate
from study import alignment


def archived_fit():
    """Expose archived variational factors without changing Adam updates or draws."""
    path=Path("src/vb.py")
    src=path.read_text()
    src=src.replace("steps=650):","steps=650, audit_seed=None):",1)
    token="    params = [loc,logsd,score_loc,score_logsd]"
    check="""    grad_check = None
    if audit_seed is not None:
        # Freeze reparameterization noise; use float64 throughout the directional check.
        ga = torch.Generator().manual_seed(audit_seed)
        zz = torch.randn((2, width), generator=ga, dtype=torch.float64)
        uu = torch.randn((2, d.n, r), generator=ga, dtype=torch.float64)
        originals = basis, x, z, y, mask, priors
        basis, x, z, y, mask, priors = (v.double() for v in originals)
        args = tuple(v.detach().double().requires_grad_() for v in (loc,logsd,score_loc,score_logsd))
        def fixed(a,b,c,e):
            return (joint(a+b.exp()*zz,c+e.exp()*uu).logsumexp(1).sum(1).mean() -
                    kl(a,b,priors).sum() - kl(c,e,1.).sum())/d.n
        grads = torch.autograd.grad(fixed(*args),args)
        rows=[]
        with torch.no_grad():
            for j, (param,g) in enumerate(zip(args,grads)):
                direction=torch.randn(param.shape,generator=ga,dtype=torch.float64)
                direction/=torch.linalg.vector_norm(direction)
                eps=1e-4
                left,right=list(args),list(args)
                left[j]=param-eps*direction
                right[j]=param+eps*direction
                finite=float((fixed(*right)-fixed(*left))/(2*eps))
                ad=float((g*direction).sum())
                rows.append(dict(finite_difference=finite,autodiff=ad,error=abs(ad-finite)))
        grad_check=dict(by_block=rows,passed=max(row["error"] for row in rows)<2e-7)
        basis,x,z,y,mask,priors=originals
"""
    if src.count(token)!=1 or src.count("return est, probs, aux, post")!=1:
        raise ValueError("Archived VB source no longer matches the verified adapter.")
    src=src.replace(token,check+token)
    src=src.replace("return est, probs, aux, post","return est, probs, aux, post, dict(global_loc=loc.detach().numpy(), global_sd=logsd.detach().exp().numpy(), local_mean=score_loc.detach().numpy(), local_sd=score_logsd.detach().exp().numpy(), gradient=grad_check)")
    scope={}
    exec(compile(src,str(path),"exec"),scope)
    return scope["variational_fit"]


def predictive(d,draws,seed):
    db,da,dp=draws
    # Average joint probability densities across posterior draws before normalizing.
    batches=[]
    from model import constants
    constants_=constants(d)
    for j,(b,a,p) in enumerate(zip(db,da,dp)):
        x=integrate(d,Params(p.astype(float),b.astype(float),a.astype(float)),8,seed+11*j)
        batches.append(x["logm"]+np.log(p)[None,:]+constants_[:,None])
    samples=np.array(batches)
    def reduce(v):
        joints=logsumexp(v,axis=0)-np.log(len(v))
        total=logsumexp(joints,axis=1)
        return dict(tau=np.exp(joints-total[:,None]),ll=float(total.sum()))
    a,b=reduce(samples[:len(samples)//2]),reduce(samples[len(samples)//2:])
    return reduce(samples),dict(draws=len(samples),inner_points=256,
                                independent_half_posterior_mae=float(abs(a["tau"]-b["tau"]).mean()),
                                independent_half_log_normalizer_diff_per_subject=abs(a["ll"]-b["ll"])/d.n)


def coverage(variables, truth):
    reports={}
    for (name,draw),actual in zip(variables.items(),truth):
        box={}
        for level in (.90,.95):
            lim=np.quantile(draw,[(1-level)/2,(1+level)/2],axis=0)
            hit=(lim[0]<=actual)&(actual<=lim[1])
            width=lim[1]-lim[0]
            box[str(level)]=dict(hit=hit.tolist(),width=width.tolist(),
                                coverage=float(hit.mean()),mean_width=float(width.mean()),interval=lim.tolist())
            if name.startswith("cov"):
                mask=np.eye(hit.shape[-1],dtype=bool)
                for label,pts in (("diagonal",mask),("off_diagonal",np.triu(~mask,k=1))):
                    box[str(level)][label]=dict(coverage=float(hit[:,pts].mean()),mean_width=float(width[:,pts].mean()))
        reports[name]=box
    return reports


def run(job):
    folder=task_path(job)
    if (folder/"result.json").exists(): return
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    config=read(CONF)
    start=perf_counter()
    data,t,target=paired(job)
    d,y,_=data["train"]
    seeds=job["seeds"]
    scale=.65 if job["tag"]=="default" else .35
    check=not job["needs"] and job["tag"]=="default"
    p=initialize(d,4,4,seeds["init"],FIT["initialization"])
    write(folder/"initial.json",dense.as_dict(p))
    state=folder/"vb-checkpoint.npz"
    if state.exists() and (folder/"vb-checkpoint.json").exists():
        with np.load(state) as a:
            vars={k:a[k] for k in ("global_loc","global_sd","local_mean","local_sd")}
            db,da,dp=(a[k] for k in ("beta","A","pi"))
            prob=a["train_tau"]
        saved=read(folder/"vb-checkpoint.json")
        aux,p= saved["diagnostics"],dense.fitted(saved["estimate"])
        vars["gradient"]=saved["gradient"]
    else:
        p,prob,aux,(db,da,dp),vars=archived_fit()(d,p,seeds["fit"],scale,config["vb_steps"],
                                                  audit_seed=seeds["synthetic"] if check else None)
        npz(state,beta=db,A=da,pi=dp,train_tau=prob,**{k:v for k,v in vars.items() if k!="gradient"})
        write(folder/"vb-checkpoint.json",dict(diagnostics=aux,estimate=dense.as_dict(p),gradient=vars["gradient"]))
    aligned=alignment(y,prob)
    db,da,dp=(v[:,aligned] for v in (db,da,dp))
    DD=(da@da.swapaxes(-2,-1)).astype(float)
    cov=DD.mean(0)
    plugin={}
    arrays={}
    log_diagnostics={}
    for split,(dd,labels,_) in data.items():
        v=integrate(dd,p,11,seeds[split],moments=check and split=="train")
        plugin[split]=metrics(labels,v["tau"][:,aligned],v["ll"],dd.mask.sum())
        arrays[f"{split}_plugin"]=v["tau"][:,aligned]
    dd,labels,_=data["test"]
    sample_count=32
    order=np.random.default_rng(seeds["test"]+3903).choice(len(db),sample_count,replace=False)
    prediction,diag=predictive(dd,(db[order],da[order],dp[order]),seeds["test"]+2100)
    log_diagnostics["posterior_predictive"]=diag
    test=metrics(labels,prediction["tau"],prediction["ll"],dd.mask.sum())
    train=metrics(y,prob[:,aligned],plugin["train"]["log_likelihood"],d.mask.sum())
    # Marginal observation log scores at the plug-in location only.
    train.pop("log_likelihood")
    train.pop("log_per_subject")
    train.pop("log_per_visit")
    if check:
        e=integrate(d,p,12,seeds["train"]+901,moments=True)
        ess=np.asarray(e["ess"])
        m=np.einsum("ik,ikr->ir",e["tau"],e["mean"])
        s=np.einsum("ik,ikr->ir",e["tau"],e["second"])-m*m
        aligned_e=e["tau"][:,aligned]
        log_diagnostics["conditional_fixed_global"]=dict(mean_rmse=float(np.sqrt(np.mean((vars["local_mean"]-m)**2))),
             variance_rmse=float(np.sqrt(np.mean((vars["local_sd"]**2-s)**2))),
             variational_vs_quadrature_label_mae_at_location=aux["local_membership_mae"],
             min_importance_ess=float(ess.min()),archived_local_gap_nats=aux["local_gap_nats"])
        arrays.update(train_qc_reference=aligned_e,train_qc_mean=m,train_qc_variance=s)
    indices=np.arange(10)
    curve=lambda D:np.stack([D.diagonal(offset=h,axis1=-2,axis2=-1).mean(-1) for h in indices],axis=-1)
    ci=coverage(dict(beta=db,pi=dp,cov_full=DD,cov_pca=DD,pattern_full=curve(DD),pattern_pca=curve(DD)),
                [t.beta,t.pi,t.D,target.D,curve(t.D),curve(target.D)])
    relatives=lambda a: float(np.mean(np.linalg.norm(cov-a,axis=(1,2))/np.linalg.norm(a,axis=(1,2))))
    arrays.update(train_variational=prob[:,aligned],test_posterior_predictive=prediction["tau"],
                  beta=db,pi=dp,covariance=DD)
    npz(folder/"predictions-and-draws.npz",**arrays)
    trace=np.array(aux["trace"])
    gate=bool(np.isfinite(trace).all() and np.all(np.isfinite(DD)) and
              (not check or vars["gradient"]["passed"]) and trace[-1,1]>=trace[0,1])
    write(folder/"result.json",dict(job=job,gate=gate,metrics=dict(train=train,test=test),plugin=plugin,
            prior_loading_sd=scale,diagnostics=aux,numerical=log_diagnostics,gradient=vars["gradient"],alignment=aligned.tolist(),
            estimate=dense.as_dict(p.take(aligned)),posterior_mean_covariance=cov.tolist(),
            posterior_covariance_sd=DD.std(0,ddof=1).tolist(),posterior_beta_sd=db.std(0,ddof=1).tolist(),
            posterior_pi_sd=dp.std(0,ddof=1).tolist(),coverage=ci,
            recovery=dict(full_relative=relatives(t.D),pca_relative=relatives(target.D),
                          beta_rmse=float(np.sqrt(np.mean((db.mean(0)-t.beta)**2))),
                          pi_rmse=float(np.sqrt(np.mean((dp.mean(0)-t.pi)**2)))),
            runtime=perf_counter()-start,peak_rss=dense.peak_rss()))


if __name__=="__main__":
    run(read(sys.argv[1]))
