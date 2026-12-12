"""Paired Oracle-only study on the frozen Bernoulli longitudinal design."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.linalg import subspace_angles
from scipy.special import expit, logsumexp
from sklearn.metrics import adjusted_rand_score
from threadpoolctl import threadpool_limits

from convergence_reference import Rule
from guarded_numerics import binary_mass
from joint_validation import logger, read
from model import Params, loadings, simulate
from study import atomic_json, class_metrics

SPEC = Path(__file__).resolve().with_name("config.json")
ROOT = Path("results/covariance-separability")
LABELS = dict(A="Original", B="Strong Contrast", C="Orthogonal Leading Subspaces", D="Strong + Orthogonal")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def config():
    cfg = read(SPEC)
    for path, key in (("src/model.py", "model_sha256"), ("configs/study.json", "study_sha256")):
        if digest(Path(path)) != cfg["frozen_inputs"][key]:
            raise ValueError(f"Frozen input changed: {path}")
    return cfg


def primary_options():
    options = read(Path("configs/study.json"))["defaults"].copy()
    del options["K"], options["r"]
    return options


def scenario_parameters(base, cfg):
    spectra = base.D.diagonal(axis1=-2, axis2=-1)
    if not np.array_equal(spectra[:, ::2], spectra[:, 1::2]):
        raise ValueError("A harmonic pair has unequal variances in the frozen input.")
    original_a, original_b = spectra[:2, ::2]
    strong_a = np.array([original_a[3] if x == "original_pair_4" else x for x in cfg["strong_a"]])
    swap = cfg["strong_b_permutation"]
    ortho = cfg["orthogonal_b_permutation"]
    pairs = {"A": (original_a, original_b), "B": (strong_a, strong_a[swap]),
             "C": (original_a, original_a[ortho]), "D": (strong_a, strong_a[ortho])}
    return {name: Params(base.pi, base.beta, np.eye(base.A.shape[1]) *
                  np.sqrt(np.repeat(np.array([a,b,a,b]), 2, axis=1))[:,None,:])
            for name,(a,b) in pairs.items()}


def gaussian_marginals(means, variances, order=48):
    from scipy.special import roots_hermitenorm
    x,w = roots_hermitenorm(order)
    return expit(means[...,None]+np.sqrt(variances[...,None])*x)@(w/np.sqrt(2*np.pi))


def design_audit(d, base, params, cfg):
    q, rank = cfg["design"]["q"], cfg["design"]["r"]
    x,z = d.x[0],d.z[0]
    time = d.time[0]
    assert (d.n,d.y.shape[1],len(base.pi),d.x.shape[-1],d.q,d.family)==(400,50,4,12,10,"binary")
    global_diag = (z@base.D[0]@z.T).diagonal()
    out={}
    for name,p in params.items():
        values, vectors = np.linalg.eigh(p.D[:2])
        assert np.array_equal(p.beta,base.beta) and np.array_equal(p.pi,base.pi)
        assert np.allclose(x@p.beta[0],x@p.beta[1]) and np.allclose(x@p.beta[2],x@p.beta[3])
        assert np.allclose(p.D[:2],p.D[2:]) and np.all(values>0) and np.allclose(values[0],values[1],atol=1e-13,rtol=0)
        assert np.allclose(values.sum(1),np.trace(base.D[0]),atol=1e-13,rtol=0)
        gap=values[:,-rank]-values[:,-rank-1]
        assert np.min(gap)>1e-10
        leading = vectors[:,:,-rank:]
        overlap = np.linalg.norm(leading[0].T@leading[1])
        if name in "CD":
            assert overlap<1e-12
        if name=="A":
            assert np.allclose(p.D,base.D,atol=1e-13,rtol=0)
        if name=="C":
            assert np.allclose(values,np.linalg.eigvalsh(base.D[:2]),atol=1e-13,rtol=0)
        a,b=p.D[:2]
        average=(a+b)/2
        logdet=lambda a:np.linalg.slogdet(a)[1]
        directed_ab=.5*(np.trace(np.linalg.solve(b,a))-q+logdet(b)-logdet(a))
        directed_ba=.5*(np.trace(np.linalg.solve(a,b))-q+logdet(a)-logdet(b))
        bhat=.5*(logdet(average)-.5*(logdet(a)+logdet(b)))
        c=z@p.D@z.T
        v=np.diagonal(c,axis1=1,axis2=2)
        m=gaussian_marginals(p.beta@x.T,v)
        v_err=float(np.max(np.abs(v-global_diag)))
        m_err=float(np.max(abs(m[::2]-m[1::2])))
        assert v_err<1e-12 and m_err<1e-12
        delta=c[0]-c[1]
        np.testing.assert_allclose(delta,2*np.einsum("h,ith->it",(a-b).diagonal()[::2],
                       np.cos(2*np.pi*(time[:,None,None]-time[None,:,None])*np.arange(1,q//2+1))),atol=1e-12,rtol=0)
        la=np.arange(1,len(z))
        latent_diff=delta[0,1:]
        out[name]=dict(design=LABELS[name],pair_spectra=np.array([a.diagonal()[::2],b.diagonal()[::2]]).tolist(),
             min_eigenvalue=float(values.min()),trace=float(values[0].sum()),gap=gap.tolist(),
             original_variance_max_diff=v_err,within_beta_probability_max_diff=m_err,
             frobenius=float(np.linalg.norm(a-b)),kl_ab=float(directed_ab),kl_ba=float(directed_ba),
             symmetric_kl_average=float((directed_ab+directed_ba)/2),bhattacharyya=float(bhat),
             principal_angles_deg=np.sort(np.rad2deg(subspace_angles(*leading))).tolist(),
             pca_explained=(values[:,-rank:].sum(1)/values.sum(1)).tolist(),
             lag_grid=(la/len(z)).tolist(),latent_lag_diff=latent_diff.tolist(),
             latent_lag_covariances=c[:2,0,1:].tolist(),
             longitudinal_offdiag_rmse=float(np.sqrt(np.mean(delta[~np.eye(len(z),dtype=bool)]**2))),
             longitudinal_max_abs=float(np.max(abs(delta))))
    return out


def score(y,tau,latent=False):
    if latent:
        target=y%2
        classes=tau.argmax(1)
        cov=tau
        out={}
        endpoint=target
    else:
        out=class_metrics(y,tau,np.arange(4))
        cube=tau.reshape(-1,2,2)
        cov=cube.sum(1)
        target=y%2
        classes=cov.argmax(1)
        endpoint=y
        out.update(fixed_confusion=confusion(y//2,cube.sum(2).argmax(1),2))
    out.update(covariance_ari=float(adjusted_rand_score(target,classes)),covariance_accuracy=float(np.mean(target==classes)),
               covariance_confusion=confusion(target,classes,2),
               covariance_brier=float(np.square(cov-np.eye(2)[target]).sum(1).mean()),
               max_posterior=float(np.max(tau,axis=1).mean()),
               entropy=float(-np.sum(tau*np.log(np.maximum(tau,1e-300)),axis=1).mean()),
               brier=float(np.square(tau-np.eye(tau.shape[1])[endpoint]).sum(1).mean()))
    return out


def confusion(y,p,n):
    return np.bincount(n*y+p,minlength=n*n).reshape(n,n).tolist()


def rng_pair(seed,base,n,T,q):
    rng=np.random.default_rng(seed)
    labels=rng.choice(len(base.pi),n,p=base.pi)
    return labels,rng.normal(size=(n,q)),rng.uniform(size=(n,T))


def evaluate(d,p,seed,power=0,order=None):
    started=perf_counter()
    v=Rule(d,p,power,seed,hermite=order,mass_reducer=binary_mass).evaluate(p)
    v["log"] = dict(power=power if order is None else None,hermite=order,seed=seed if order is None else None,
                    ll=v["ll"],min_ess=float(v["ess"].min()),p01_ess=float(np.quantile(v["ess"],.01)),
                    seconds=perf_counter()-started)
    return v


def check(d,reference,other,cfg):
    a,b=reference["tau"],other["tau"]
    pred=lambda p:[p.argmax(1),p.reshape(-1,2,2).sum(1).argmax(1),p.reshape(-1,2,2).sum(2).argmax(1)]
    disagreements=[float(np.mean(x!=y)) for x,y in zip(pred(a),pred(b))]
    values=dict(mean_abs_probability_difference=float(abs(a-b).mean()),
                max_abs_probability_difference=float(abs(a-b).max()),map_disagreement=max(disagreements),
                map_disagreement_by_target=disagreements,
                absolute_ll_difference_per_subject=abs(reference["ll"]-other["ll"])/d.n)
    return dict(values,passed=all(values[k]<=v for k,v in cfg["precision"].items()))


def full_oracle(d,p,seed,cfg,log):
    previous=None
    records=[]
    for power in cfg["full"]["powers"]:
        runs=[evaluate(d,p,seed+power*101+i,power=power) for i in range(cfg["full"]["scrambles_per_power"])]
        combined=dict(tau=np.mean([x["tau"] for x in runs],axis=0),ll=np.mean([x["ll"] for x in runs]))
        checks=dict(independent=check(d,*runs,cfg))
        if previous is not None:
            checks["previous_budget"]=check(d,combined,previous,cfg)
        row=dict(power=power,runs=[x["log"] for x in runs],checks=checks)
        records.append(row)
        log(dict(kind="full_quadrature",**row))
        if previous is not None and all(x["passed"] for x in checks.values()):
            return combined,dict(passed=True,history=records,chosen_power=power)
        previous=combined
    return combined,dict(passed=False,history=records,chosen_power=power)


def pca_oracle(d,p,seed,cfg,log):
    g,h=[evaluate(d,p,seed,order=cfg["pca"][k]) for k in ("primary_hermite","check_hermite")]
    records=[]
    for power in cfg["pca"]["rqmc_powers"]:
        q=evaluate(d,p,seed+811+power,power=power)
        checks=dict(hermite=check(d,h,g,cfg),independent=check(d,h,q,cfg))
        records.append(dict(hermite=[g["log"],h["log"]],rqmc=q["log"],checks=checks))
        log(dict(kind="pca_quadrature",**records[-1]))
        if all(x["passed"] for x in checks.values()):
            return h,dict(passed=True,history=records,chosen_hermite=cfg["pca"]["check_hermite"])
    return h,dict(passed=False,history=records,chosen_hermite=cfg["pca"]["check_hermite"])


def run(rep):
    cfg=config()
    seed=cfg["seeds"][rep-1]
    template,_,base=simulate(seed,**primary_options())
    params=scenario_parameters(base,cfg)
    y,N,U=rng_pair(seed,base,template.n,template.y.shape[1],template.q)
    folder=ROOT/f"rep-{rep:02d}"
    folder.mkdir(parents=True,exist_ok=True)
    for name,p in params.items():
        path=folder/f"{name}.json"
        if path.exists():
            if read(path)["config_sha256"]!=digest(SPEC):
                raise ValueError(f"Cached run uses different configuration: {path}")
            continue
        write=logger(folder/f"{name}.jsonl")
        start=perf_counter()
        b=(p.A[y]@N[...,None])[...,0]
        e=(template.x@p.beta[y,:,None]+template.z@b[...,None])[...,0]
        d=type(template)(template.x,(U<expit(e)).astype(float),template.mask,template.time,template.q,template.family)
        # Values are compared within matched underlying labels and Gaussian/Uniform draws.
        mh=cfg["integration_seed_base"]+100003*rep
        write(dict(kind="start",rep=rep,scenario=name,seed=seed,integration_seed=mh,config_sha256=digest(SPEC)))
        D=p.D[:2]
        logmass=np.array([-.5*(np.einsum("iq,qi->i",b,np.linalg.solve(H,b.T))+np.linalg.slogdet(H)[1])
                          for H in D]).T+np.log(p.pi.reshape(2,2).sum(0))
        latent=np.exp(logmass-logsumexp(logmass,axis=1,keepdims=True))
        pca=Params(p.pi,p.beta,loadings(p.D,cfg["design"]["r"]))
        full,audit=full_oracle(d,p,mh,cfg,write)
        low,low_audit=pca_oracle(d,pca,mh,cfg,write)
        out=dict(rep=rep,scenario=name,seed=seed,integration_seed=mh,config_sha256=digest(SPEC),
                 realized_counts=np.bincount(y,minlength=4).tolist(),mean_response=float(d.y.mean()),
                 matched_label_sha256=hashlib.sha256(y.tobytes()).hexdigest(),
                 gaussian_sha256=hashlib.sha256(N.tobytes()).hexdigest(),uniform_sha256=hashlib.sha256(U.tobytes()).hexdigest(),
                 latent=score(y,latent,True),full=score(y,full["tau"]),pca=score(y,low["tau"]),
                 ll=dict(full=float(full["ll"]),pca=float(low["ll"])),precision=dict(full=audit,pca=low_audit),seconds=perf_counter()-start)
        # Preserve posterior scores, realized labels and longitudinal responses for reproducibility.
        np.savez_compressed(folder/f"{name}-posterior.npz",labels=y,responses=d.y.astype(np.uint8),
                            latent=latent,full=full["tau"],pca=low["tau"])
        atomic_json(path,out)
        write(dict(kind="end",seconds=out["seconds"],full_passed=audit["passed"],pca_passed=low_audit["passed"]))
        print(f"rep {rep} {name}: full={audit['passed']}, pca={low_audit['passed']}, {out['seconds']:.1f}s",flush=True)


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--jobs",type=int,default=2)
    args=cli.parse_args()
    cfg=config()
    ROOT.mkdir(parents=True,exist_ok=True)
    d,_,base=simulate(cfg["seeds"][0],**primary_options())
    params=scenario_parameters(base,cfg)
    audit=design_audit(d,base,params,cfg)
    atomic_json(ROOT/"design.json",dict(config_sha256=digest(SPEC),beta=base.beta.tolist(),pi=base.pi.tolist(),scenarios=audit))
    print("All covariance and single-visit design checks passed.",flush=True)
    with threadpool_limits(limits=1),ProcessPoolExecutor(max_workers=args.jobs) as pool:
        for f in as_completed([pool.submit(run,rep) for rep in range(1,len(cfg["seeds"])+1)]):
            f.result()
    print("Phase 1 complete. The pilot does not invoke any estimator.",flush=True)


if __name__=="__main__":
    main()
