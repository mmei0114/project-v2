"""Five matched Easy fits using the frozen production fit and certificate."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
from subprocess import run as subprocess_run
import sys
from time import perf_counter
import traceback

import numpy as np
from scipy.special import expit
from threadpoolctl import threadpool_limits

from adaptive_mcem import fitted
from convergence_reference import as_dict
from guarded_validation import Precision
from model import Params, initialize, loadings, simulate
from sample_size_pilot import Profiler, machine, utc_now
from study import alignment, atomic_json, recovery
from validate_fixed_endpoint import BASE_CONFIG, CONFIG, STUDY, digest, finish, fit, protocol, read

SPEC = Path(__file__).resolve().with_name("config.json")
ROOT = Path("results/easy-mle-pilot")
CAL = Path("results/difficulty-calibration")
CAL_SPEC = Path("research-notes/difficulty-calibration/config.json")
PRIOR_PATH = Path(__file__).resolve().parents[1]/"covariance-separability"/"run.py"
loader = spec_from_file_location("easy_prior_oracle", PRIOR_PATH)
prior = module_from_spec(loader)
loader.loader.exec_module(prior)
METHODS = ("mle","full","pca")


def settings():
    pilot = read(SPEC)
    for path,key in ((CAL_SPEC,"calibration_sha256"),(CAL/"design.json","calibration_design_sha256"),
                     (CONFIG,"production_sha256")):
        if digest(path)!=pilot[key]:
            raise ValueError(f"Frozen input changed: {path}")
    cfg = read(CAL_SPEC)
    if len(set(cfg["confirmation_seeds"]+cfg["search_seeds"]+pilot["test_seeds"]))!=13:
        raise ValueError("Training, search and test seeds must be disjoint.")
    if read(CAL/"selection.json")["primary"]!=pilot["scenario"]:
        raise ValueError("The requested Easy design is not the archived primary.")
    return pilot,cfg,protocol()


def parameter_inputs(pilot,cfg):
    design=read(CAL/"design.json")["scenarios"][pilot["scenario"]]
    _,_,base=simulate(cfg["confirmation_seeds"][0],**prior.primary_options())
    a,b=np.asarray(design["pair_spectra"])
    # The calibration archives variances computed from the actual loading squares.
    # Their positive diagonal square root reproduces the original loading bit for bit.
    beta0=(base.beta[0]+base.beta[2])/2
    truth=Params(base.pi,beta0+1.5*(base.beta-beta0),
                 np.eye(10)*np.sqrt(np.repeat([a,b,a,b],2,axis=1))[:,None,:])
    target=Params(truth.pi,truth.beta,loadings(truth.D,4))
    assert np.array_equal(truth.D[:2],truth.D[2:])
    assert np.linalg.eigvalsh(truth.D).min()>0
    assert np.max(abs(np.linalg.eigvalsh(truth.D[0])-np.linalg.eigvalsh(truth.D[1])))<1e-13
    assert np.allclose(np.trace(truth.D,axis1=1,axis2=2),np.trace(base.D[0]),atol=1e-13,rtol=0)
    orth=float(np.linalg.norm(target.A[0].T@target.A[1]))
    assert orth<1e-13 and abs(np.trace(target.D[0])/np.trace(truth.D[0])-design["pca_variance_fraction"])<1e-13
    template,_,_=simulate(cfg["confirmation_seeds"][0],**prior.primary_options())
    eta=truth.beta@template.x[0].T
    var=np.einsum("ti,kij,tj->kt",template.z[0],truth.D,template.z[0])
    m=prior.gaussian_marginals(eta,var)
    assert np.allclose(var,np.trace(base.D[0]),atol=1e-13,rtol=0)
    assert np.allclose(m[::2],m[1::2],atol=1e-13,rtol=0)
    return truth,target,dict(leading_cross_norm=orth,trace=float(np.trace(truth.D[0])),
                      explained_fraction=float(np.trace(target.D[0])/np.trace(truth.D[0])),
                      min_eigenvalue=float(np.linalg.eigvalsh(truth.D).min()),
                      single_visit_variance_error=float(np.max(abs(var-np.trace(base.D[0])))),
                      single_visit_marginal_error=float(np.max(abs(m[::2]-m[1::2]))))


def simulate_easy(seed,n,truth):
    template,_,base=simulate(seed,**dict(prior.primary_options(),n=n))
    labels,N,U=prior.rng_pair(seed,base,n,template.y.shape[1],template.q)
    b=(truth.A[labels]@N[...,None])[...,0]
    eta=(template.x@truth.beta[labels,:,None]+template.z@b[...,None])[...,0]
    template.y=(U<expit(eta)).astype(float)
    assert (template.x.shape,template.z.shape,template.family)==((n,50,12),(n,50,10),"binary")
    return template,labels


def norm(x):
    return float(np.linalg.norm(x))


def assess_parameters(d,truth,target,p):
    cov=recovery(d,truth,p)
    z=d.z[0]
    actual=z@truth.D@z.T
    estimate=z@p.D@z.T
    kc,kh=np.triu_indices(4,1)
    off=~np.eye(d.q,dtype=bool)
    temporal_off=~np.eye(z.shape[0],dtype=bool)
    contrasts=[]
    for k,h in zip(kc,kh):
        diff=truth.D[k]-truth.D[h]
        est=p.D[k]-p.D[h]
        size=norm(diff)
        contrasts.append(dict(classes=[int(k+1),int(h+1)],truth_norm=size,estimated_norm=norm(est),
                              relative_error=norm(est-diff)/size if size>1e-12 else None,
                              absolute_error=norm(est-diff)))
    projectors=[]
    for L in p.A:
        U=np.linalg.svd(L,full_matrices=False)[0]
        projectors.append(U@U.T)
    pooled=np.stack([p.D[[0,2]].mean(0),p.D[[1,3]].mean(0)])
    eig,vec=np.linalg.eigh(pooled)
    a,b=vec[:,:,-4:]
    angles=np.rad2deg(np.arccos(np.clip(np.linalg.svd(a.T@b,compute_uv=False),0,1)))
    eigen=np.linalg.eigvalsh(p.D)[:,-4:][:,::-1]
    true_eig=np.linalg.eigvalsh(truth.D)[:,-4:][:,::-1]
    N=d.y.shape[1]
    # Compare the full estimated time-by-time covariance, then summarize all entries of each lag.
    lag=np.arange(N)
    lt=lambda M:np.stack([M.diagonal(offset=i,axis1=-2,axis2=-1).mean(-1) for i in lag],axis=-1)
    err=estimate-actual
    return dict(beta_rmse=float(np.sqrt(np.mean((p.beta-truth.beta)**2))),
                pi_rmse=float(np.sqrt(np.mean((p.pi-truth.pi)**2))),
                covariance_by_class=cov,full_relative=float(np.mean([x["rel_D"] for x in cov])),
                pca_relative=float(np.mean([norm(est-obj)/norm(obj) for est,obj in zip(p.D,target.D)])),
                pca_relative_full_denominator=float(np.mean([x["target_dist"] for x in cov])),
                projection=float(np.mean([x["subspace"] for x in cov])) if all(x["subspace"] is not None for x in cov) else None,
                eigenvalues=eigen.tolist(),true_eigenvalues=true_eig.tolist(),
                eigenvalue_rmse=float(np.sqrt(np.mean((eigen-true_eig)**2))),
                eigenvalue_rmse_per_class=np.sqrt(np.mean((eigen-true_eig)**2,axis=1)).tolist(),
                harmonic_variances=p.D.diagonal(axis1=-2,axis2=-1).reshape(4,5,2).mean(-1).tolist(),
                offdiag_relative=float(np.mean([norm(D[off])/norm(obj) for D,obj in zip(p.D,truth.D)])),
                covariance_contrasts=contrasts,
                nonzero_contrast_error=float(np.mean([x["relative_error"] for x in contrasts if x["relative_error"] is not None])),
                null_contrast_norm=float(np.mean([x["estimated_norm"] for x in contrasts if x["relative_error"] is None])),
                pooled_group_angles=np.sort(angles).tolist(),
                within_group_projection_distances=[norm(projectors[k]-projectors[h])/np.sqrt(8.) for k,h in ((0,2),(1,3))],
                longitudinal_relative=float(np.mean([x["longitudinal"] for x in cov])),
                longitudinal_offdiag_relative=float(np.mean([norm(o[temporal_off])/norm(v[temporal_off]) for o,v in zip(err,actual)])),
                lag_mean_rmse=float(np.sqrt(np.mean((lt(estimate)-lt(actual))**2))),
                fixed_trajectory=(p.beta@d.x[0].T).tolist(),true_fixed_trajectory=(truth.beta@d.x[0].T).tolist(),
                time=d.time[0].tolist(),lag=(d.time[0]-d.time[0,0]).tolist(),
                longitudinal_lag=lt(estimate).tolist(),true_longitudinal_lag=lt(actual).tolist())


def metrics(y,tau,ll):
    return dict(prior.score(y,tau),log_likelihood=float(ll),log_per_subject=float(ll)/len(y))


def log_function(folder,prof):
    events=folder/"iterations.jsonl"
    start=perf_counter()
    def log(row):
        enriched=dict(row,utc=utc_now(),elapsed_run=perf_counter()-start)
        with events.open("a") as f:
            f.write(json.dumps(enriched,allow_nan=False)+"\n")
        if row.get("kind") in ("accepted","newton_accepted") and "p" in row:
            atomic_json(folder/"checkpoint-last-accepted.json",enriched)
        if row.get("phase") in ("PX","joint Newton"):
            prof.stage=row["phase"]
        if row.get("kind") in ("fixed_map","information","endpoint_likelihood","terminal_subject_chains",
                               "terminal_full_chains","reference_optimizer","reference_likelihood"):
            prof.stage="audit "+row["kind"]
    return log


def worker(rep,pilot,cal,core):
    folder=ROOT/f"rep-{rep:02d}"
    folder.mkdir(parents=True,exist_ok=True)
    meta=dict(rep=rep,spec_sha256=digest(SPEC),production_sha256=digest(CONFIG),
              data_seed=cal["confirmation_seeds"][rep-1],test_seed=pilot["test_seeds"][rep-1],
              init_seed=pilot["init_seeds"][rep-1],fit_seed=pilot["sample_seeds"][rep-1]+903719,
              test_integration_seed=pilot["test_oracle_seed_base"]+100003*rep)
    final=folder/"result.json"
    if final.is_file():
        if any(read(final)[k]!=v for k,v in meta.items()):
            raise ValueError("Different metadata on an existing completed run.")
        return
    atomic_json(folder/"config.json",meta)
    prof=Profiler(folder,pilot["audit_profile_interval_seconds"])
    log=log_function(folder,prof)
    log(dict(kind="attempt_start",meta=meta))
    outcome="complete"
    try:
        with threadpool_limits(limits=1):
            with prof.phase("simulation"):
                truth,target,checks=parameter_inputs(pilot,cal)
                train,y=simulate_easy(meta["data_seed"],pilot["train_n"],truth)
                test,yt=simulate_easy(meta["test_seed"],pilot["test_n"],truth)
                source=CAL/"confirmation"/f"rep-{rep:02d}"/pilot["scenario"]
                archive=read(source.parent/f"{source.name}.json")
                with np.load(source.parent/f"{source.name}.npz") as z:
                    if archive["seed"]!=meta["data_seed"] or not np.array_equal(y,z["labels"]) or not np.array_equal(train.y,z["responses"]):
                        raise ArithmeticError("The training replay differs from the calibrated Easy dataset.")
                    archived_post={name:z[name] for name in ("full","pca")}
            policy=Precision(train,read(BASE_CONFIG))
            fit_path=folder/"checkpoint-fit.json"
            audit_path=folder/"checkpoint-certificate.json"
            if fit_path.exists():
                cp=read(fit_path)
                if cp["meta"]!=meta:
                    raise ValueError("Mismatched fit checkpoint.")
                p,run=fitted(cp["p"]),cp["run"]
                log(dict(kind="restored_fit_checkpoint"))
            else:
                with prof.phase("initialization"):
                    p=initialize(train,4,4,meta["init_seed"],core["initialization"])
                    atomic_json(folder/"checkpoint-initial.json",as_dict(p))
                with prof.phase("optimization"):
                    p,run=fit(train,p,policy,core,meta["fit_seed"],log)
                    atomic_json(fit_path,dict(meta=meta,p=as_dict(p),run=run))
            if audit_path.exists():
                cp=read(audit_path)
                if cp["meta"]!=meta:
                    raise ValueError("Mismatched audit checkpoint.")
                audit=cp["audit"]
                log(dict(kind="restored_audit_checkpoint"))
            else:
                with prof.phase("fixed_endpoint_audit"):
                    audit=finish(p,policy,core,meta["fit_seed"],log,run["moves"])
                    atomic_json(audit_path,dict(meta=meta,audit=audit))
            with prof.phase("mle_assessment"):
                order=audit["likelihood"]["hermite"][-1]["order"]
                train_e=policy.hermite(p,order)
                test_e=policy.hermite(p,order,d=test)
                perm=alignment(y,train_e["tau"])
                aligned=p.take(perm)
                train_mle=train_e["tau"][:,perm]
                test_mle=test_e["tau"][:,perm]
                assessment=dict(train=dict(mle=metrics(y,train_mle,train_e["ll"])),
                                test=dict(mle=metrics(yt,test_mle,test_e["ll"])))
                par=assess_parameters(train,truth,target,aligned)
            with prof.phase("test_full_oracle"):
                full,full_audit=prior.full_oracle(test,truth,meta["test_integration_seed"],cal,log)
            with prof.phase("test_pca_oracle"):
                pca,pca_audit=prior.pca_oracle(test,target,meta["test_integration_seed"],cal,log)
            for name,out in (("full",full),("pca",pca)):
                train_ll=archive["precision"][name]["history"][-1]
                ll=(np.mean([a["ll"] for a in train_ll["runs"]]) if name=="full" else train_ll["hermite"][-1]["ll"])
                assessment["train"][name]=metrics(y,archived_post[name],ll)
                assessment["test"][name]=metrics(yt,out["tau"],out["ll"])
            np.savez_compressed(folder/"posteriors.npz",train_y=y,test_y=yt,train_response=train.y,test_response=test.y,
                                train_mle=train_mle,test_mle=test_mle,train_full=archived_post["full"],
                                train_pca=archived_post["pca"],test_full=full["tau"],test_pca=pca["tau"])
            payload=dict(**meta,run=run,**audit,assessment=assessment,parameters=par,p=as_dict(p),aligned=as_dict(aligned),
                         alignment=perm.tolist(),truth=as_dict(truth),target=as_dict(target),dgp_checks=checks,
                         heldout_oracle_precision=dict(full=full_audit,pca=pca_audit),
                         archived_oracle_precision=archive["precision"])
    except Exception:
        outcome="error"
        payload=dict(**meta,error=traceback.format_exc())
        log(dict(kind="error",error=payload["error"]))
    payload.update(profile=prof.close(),status=outcome,machine=machine())
    atomic_json(final if outcome=="complete" else folder/"failure.json",payload)
    if outcome=="error":
        raise RuntimeError(payload["error"])
    print(f"rep {rep}: certified={payload['certificate']['certified']}, test ARI={payload['assessment']['test']['mle']['ari']:.4f}",flush=True)


def run_all(pilot,jobs):
    def launch(rep):
        folder=ROOT/f"rep-{rep:02d}"
        folder.mkdir(parents=True,exist_ok=True)
        with (folder/"process.log").open("a") as stream:
            rc=subprocess_run([sys.executable,__file__,"--worker",str(rep)],stdout=stream,stderr=stream).returncode
        print(f"rep {rep} worker exit {rc}",flush=True)
        return rc
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        codes=[f.result() for f in as_completed([pool.submit(launch,r) for r in pilot["replicates"]])]
    return int(any(codes))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--jobs",type=int)
    cli.add_argument("--worker",type=int)
    args=cli.parse_args()
    pilot,cal,core=settings()
    if args.worker is not None:
        if args.worker not in pilot["replicates"]:
            raise ValueError("Replicate outside locked cohort.")
        worker(args.worker,pilot,cal,core)
    else:
        raise SystemExit(run_all(pilot,args.jobs or pilot["worker_count"]))
