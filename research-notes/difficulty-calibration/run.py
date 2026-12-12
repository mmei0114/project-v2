"""Paired Oracle calibration with a frozen search and confirmation split."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from statistics import mean
from time import perf_counter

import numpy as np
from scipy.special import expit, logsumexp, ndtr, logit
from threadpoolctl import threadpool_limits

from joint_validation import logger, read
from model import Params, loadings, simulate
from study import atomic_json

prior_path=Path(__file__).resolve().parents[1]/"covariance-separability"/"run.py"
prior_spec=spec_from_file_location("calibration_separability",prior_path)
prior=module_from_spec(prior_spec)
prior_spec.loader.exec_module(prior)

SPEC=Path(__file__).with_name("config.json")
ROOT=Path("results/difficulty-calibration")
PREVIOUS=Path("results/covariance-separability/summary.json")


def hash_file(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def signature():
    return dict(config=hash_file(SPEC),primary=hash_file(Path("src/model.py")),
                previous_config=hash_file(Path(__file__).resolve().parents[1]/"covariance-separability/config.json"))


def named(s,gamma):
    return f"{s}-g{gamma:.1f}"


def make_scenarios(base,cfg):
    prev=prior.scenario_parameters(base,prior.config())["B"]
    total=float(np.trace(base.D[0]))
    cov={"B":prev.A}
    for k,eps in cfg["balanced_epsilon"].items():
        leading=(total-6*eps)/4
        a,b=([leading,leading,eps,eps,eps],[eps,eps,leading,leading,eps])
        cov[k]=np.eye(10)*np.sqrt(np.repeat([a,b,a,b],2,axis=1))[:,None,:]
    center=(base.beta[0]+base.beta[2])/2
    return {named(k,g):Params(base.pi,center+g*(base.beta-center),A)
            for k,A in cov.items() for g in cfg["gammas"]}


def tail_fraction(mu,var,edge):
    sigma=np.sqrt(var)
    return ndtr((logit(edge)-mu)/sigma)+ndtr((mu-logit(1-edge))/sigma)


def distribution(x,edges):
    return dict(quantiles=np.quantile(x,[0,.01,.05,.25,.5,.75,.95,.99,1]).tolist(),
                mean=float(x.mean()),
                tails={str(edge):float(np.mean((x<edge)|(x>1-edge))) for edge in edges})


def verify(d,base,scenarios,cfg):
    assert (d.n,d.y.shape[1],len(base.pi),d.x.shape[-1],d.q,d.family)==(400,50,4,12,10,"binary")
    if set(cfg["search_seeds"])&set(cfg["confirmation_seeds"]):
        raise ValueError("Independent confirmation seeds must be disjoint from search.")
    trace=np.trace(base.D[0])
    X,Z=d.x[0],d.z[0]
    edges=cfg["saturation_thresholds"]
    out={}
    for k,p in scenarios.items():
        vals,vecs=np.linalg.eigh(p.D[:2])
        assert vals.min()>0 and np.allclose(vals[0],vals[1],atol=1e-13,rtol=0)
        assert np.allclose(vals.sum(1),trace,atol=1e-13,rtol=0)
        assert np.array_equal(p.pi,base.pi) and np.array_equal(p.D[:2],p.D[2:])
        v=np.einsum("ti,kij,tj->kt",Z,p.D,Z)
        m=p.beta@X.T
        err=float(np.max(abs(v-trace)))
        assert err<1e-12
        assert np.array_equal(m[::2],m[1::2])
        assert np.allclose((p.beta[0]+p.beta[2])/2,(base.beta[0]+base.beta[2])/2)
        assert np.allclose(p.beta[0]-p.beta[2],float(k[3:])*(base.beta[0]-base.beta[2]))
        marginal=prior.gaussian_marginals(m,v)
        marginal_error=float(np.max(abs(marginal[::2]-marginal[1::2])))
        assert marginal_error<1e-12
        angles=np.sort(np.rad2deg(np.arccos(np.clip(np.linalg.svd(vecs[0,:,-4:].T@vecs[1,:,-4:],compute_uv=False),0,1))))
        gap=vals[:,-4]-vals[:,-5]
        assert gap.min()>0
        if k.startswith(("E","F")):
            assert np.allclose(angles,90.,atol=1e-10)
        out[k]=dict(pair_spectra=p.D[:2].diagonal(axis1=-2,axis2=-1)[:,::2].tolist(),
                    min_eigenvalue=float(vals.min()),spectral_gap=gap.tolist(),trace=float(vals.sum(1)[0]),
                    principal_angles=angles.tolist(),variance_error=err,marginal_error=marginal_error,
                    pca_variance_fraction=float(vals[0,-4:].sum()/trace),
                    model_marginal_probabilities=distribution(marginal,edges),
                    expected_conditional_tails={str(e):float(np.mean(p.pi@tail_fraction(m,v,e))) for e in edges},
                    expected_conditional_tails_by_fixed={str(e):[float(a) for a in tail_fraction(m,v,e)[::2].mean(1)] for e in edges},
                    fixed_predictor_min_max=[float(m.min()),float(m.max())])
    return out


def task(stage,rep,names):
    cfg=read(SPEC)
    seeds=cfg["search_seeds" if stage=="search" else "confirmation_seeds"]
    seed=seeds[rep-1]
    template,_,base=simulate(seed,**prior.primary_options())
    choices=make_scenarios(base,cfg)
    y,normal,uniform=prior.rng_pair(seed,base,template.n,template.y.shape[1],template.q)
    folder=ROOT/stage/f"rep-{rep:02d}"
    folder.mkdir(parents=True,exist_ok=True)
    mh=cfg["integration_seed"][stage]+100003*rep
    match={k:hashlib.sha256(x.tobytes()).hexdigest() for k,x in (("labels",y),("normal",normal),("uniform",uniform))}
    source=signature()
    for name in names:
        path=folder/f"{name}.json"
        if path.exists():
            if read(path)["signature"]!=source:
                raise ValueError(f"Cached run has a different configuration: {path}")
            continue
        started=perf_counter()
        log=logger(path.with_suffix(".jsonl"))
        par=choices[name]
        b=(par.A[y]@normal[...,None])[...,0]
        probs=expit((template.x@par.beta[y,:,None]+template.z@b[...,None])[...,0])
        d=type(template)(template.x,(uniform<probs).astype(float),template.mask,template.time,template.q,template.family)
        trunc=Params(par.pi,par.beta,loadings(par.D,4))
        log(dict(kind="start",stage=stage,rep=rep,case=name,seed=seed,scramble_seed=mh,signature=source))
        low,low_audit=prior.pca_oracle(d,trunc,mh,cfg,log)
        result=dict(case=name,rep=rep,seed=seed,stage=stage,signature=source,match=match,
                    counts=np.bincount(y,minlength=4).tolist(),response_mean=float(d.y.mean()),
                    conditional=distribution(probs,cfg["saturation_thresholds"]),
                    conditional_by_fixed={str(k):distribution(probs[y//2==k],cfg["saturation_thresholds"]) for k in (0,1)},
                    pca=prior.score(y,low["tau"]),precision={"pca":low_audit})
        arrays=dict(labels=y,responses=d.y.astype(np.uint8),pca=low["tau"])
        if stage=="confirmation":
            full,full_audit=prior.full_oracle(d,par,mh,cfg,log)
            H=par.D[:2]
            log_mass=np.array([-.5*(np.einsum("iq,qi->i",b,np.linalg.solve(a,b.T))+np.linalg.slogdet(a)[1])
                               for a in H]).T+np.log(par.pi.reshape(2,2).sum(0))
            latent=np.exp(log_mass-logsumexp(log_mass,axis=1,keepdims=True))
            result.update(full=prior.score(y,full["tau"]),latent=prior.score(y,latent,True))
            result["precision"]["full"]=full_audit
            arrays.update(full=full["tau"],latent=latent)
        result["seconds"]=perf_counter()-started
        np.savez_compressed(path.with_suffix(".npz"),**arrays)
        atomic_json(path,result)
        log(dict(kind="end",seconds=result["seconds"],passed={k:v["passed"] for k,v in result["precision"].items()}))
        print(stage,rep,name, {k:v["passed"] for k,v in result["precision"].items()},f'{result["seconds"]:.1f}s',flush=True)


def observations(stage,names,cfg):
    ids=cfg["search_seeds" if stage=="search" else "confirmation_seeds"]
    result={k:[] for k in names}
    for i,seed in enumerate(ids,1):
        group=[read(ROOT/stage/f"rep-{i:02d}"/f"{k}.json") for k in names]
        ref=group[0]["match"]
        for k,row in zip(names,group):
            if row["match"]!=ref or row["signature"]!=signature() or row["seed"]!=seed:
                raise ValueError(f"Unmatched or mismatched records in {stage}, replicate {i}.")
            result[k].append(row)
    return result


def selection(cfg,names):
    rows=observations("search",names,cfg)
    spec=cfg["easy"]
    summaries={}
    for name,r in rows.items():
        m={k:mean(x["pca"][k] for x in r) for k in ("ari","fixed","covariance_accuracy")}
        sat=mean(x["conditional"]["tails"]["0.01"] for x in r)
        gap=sum(max(0.,spec[k]-m[mkey]) for k,mkey in
                (("ari","ari"),("fixed_accuracy","fixed"),("covariance_accuracy","covariance_accuracy")))
        gap+=max(0.,sat-spec["max_mean_conditional_extreme"])
        summaries[name]=dict(**m,conditional_extreme=sat,shortfall=gap,
                             qualified=all(x["precision"]["pca"]["passed"] for x in r))
    eligible=[k for k in names if summaries[k]["qualified"]]
    if len(eligible)<3:
        raise ArithmeticError("Fewer than three search candidates passed numerical checks.")
    key=lambda k:(summaries[k]["shortfall"],float(k[3:]),cfg["source_order"].index(k[0]))
    primary=min(eligible,key=key)
    lower=set(eligible)-{primary}
    m=cfg["moderate"]
    baseline="B-g1.0"
    moderate=(baseline if baseline in lower and m["min_ari"]<=summaries[baseline]["ari"]<=m["max_ari"] else
              min(lower,key=lambda k:(abs(summaries[k]["ari"]-m["target_ari"]),float(k[3:]),cfg["source_order"].index(k[0]))))
    alt=min([k for k in lower-{moderate} if k[0]!=primary[0]],key=key)
    selected=dict(primary=primary,moderate=moderate,alternative=alt,summaries=summaries,signature=signature())
    path=ROOT/"selection.json"
    if path.exists() and read(path)!=selected:
        raise ValueError("Archived screening decision disagrees with reproduced selection.")
    atomic_json(path,selected)
    print("Frozen screening decision:",{k:selected[k] for k in ("primary","moderate","alternative")},flush=True)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage",choices=("search","select","confirmation"))
    ap.add_argument("--jobs",type=int,default=2)
    args=ap.parse_args()
    cfg=read(SPEC)
    d,_,base=simulate(cfg["search_seeds"][0],**prior.primary_options())
    names=list(make_scenarios(base,cfg))
    ROOT.mkdir(parents=True,exist_ok=True)
    atomic_json(ROOT/"design.json",dict(signature=signature(),settings=cfg,scenarios=verify(d,base,make_scenarios(base,cfg),cfg)))
    if args.stage=="select":
        selection(cfg,names)
        return
    if args.stage=="confirmation":
        lock=read(ROOT/"selection.json")
        if lock["signature"]!=signature():
            raise ValueError("The screening decision uses a different protocol.")
        names=[lock[k] for k in ("primary","moderate","alternative")]
    n=len(cfg["search_seeds" if args.stage=="search" else "confirmation_seeds"])
    with threadpool_limits(limits=1), ProcessPoolExecutor(max_workers=args.jobs) as pool:
        for f in as_completed([pool.submit(task,args.stage,i,names) for i in range(1,n+1)]):
            f.result()


if __name__=="__main__":
    main()
