"""Paired dense-covariance pilot with the immutable production estimator."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import subprocess
import sys
from time import perf_counter
import traceback

import numpy as np
from scipy.linalg import subspace_angles
from scipy.special import chdtri, gammaln, ndtri
from scipy.stats import qmc
from threadpoolctl import threadpool_limits

from adaptive_mcem import fitted
from convergence_reference import Rule, as_dict
from guarded_numerics import binary_mass
from guarded_validation import Precision
from model import DF, Params, design, initialize, loadings, mode_geometry, predictors
from study import alignment, atomic_json
from validate_fixed_endpoint import BASE_CONFIG, digest, finish, fit, read

DIR = Path(__file__).resolve().parent
ROOT = Path("results/dense-covariance-pilot")
SPEC = DIR / "config.json"
INPUT = DIR / "covariance-input.json"
METHODS = ("mle", "full", "pca")
easy_spec = spec_from_file_location("dense_easy_helpers", DIR.parent/"easy-mle-pilot"/"run.py")
easy = module_from_spec(easy_spec)
easy_spec.loader.exec_module(easy)


def settings():
    plan=read(SPEC)
    if digest(INPUT)!=plan["matrix_sha256"] or digest(easy.SPEC)!=plan["easy_settings_sha256"]:
        raise ValueError("A frozen pilot input has changed.")
    pilot,cal,core=easy.settings()
    return plan,pilot,cal,core


def inputs():
    plan,pilot,cal,_=settings()
    ref,_,_=easy.parameter_inputs(pilot,cal)
    source=read(INPUT)
    coords=[f"{function}{h}" for h in range(1,6) for function in ("cos","sin")]
    assert source["q"]==10 and source["coordinate_order"]==coords
    t=(np.arange(50)+.37)/50
    X=design(t,10)
    Z=X[:,:10]
    probe=np.column_stack([np.sqrt(2)*f(2*np.pi*h*t) for h in range(1,6) for f in (np.cos,np.sin)])
    np.testing.assert_allclose(Z,probe,atol=1e-13,rtol=0)
    D=np.array([source["D_A"],source["D_B"]])
    assert D.shape==(2,10,10) and np.isfinite(D).all()
    np.testing.assert_allclose(D,D.swapaxes(-1,-2),atol=1e-13,rtol=0)
    spectra,U=np.linalg.eigh(D)
    assert spectra.min()>0
    root=np.linalg.cholesky(D)
    truth=Params(ref.pi,ref.beta,root[[0,1,0,1]])
    np.testing.assert_allclose(truth.D,D[[0,1,0,1]],atol=1e-13,rtol=0)
    target=Params(truth.pi,truth.beta,loadings(truth.D,4))
    kernel=Z@D@Z.T
    kernel_target=Z@target.D[:2]@Z.T
    var=kernel.diagonal(axis1=-2,axis2=-1)
    var_target=kernel_target.diagonal(axis1=-2,axis2=-1)
    mu=truth.beta[[0,2]]@X.T
    m=easy.prior.gaussian_marginals(mu[:,None,:],var[None,:,:])
    m_target=easy.prior.gaussian_marginals(mu[:,None,:],var_target[None,:,:])
    trace=D.trace(axis1=1,axis2=2)
    audit=dict(coordinates=coords,fourier_max_difference=float(np.max(abs(Z-probe))),trace=trace.tolist(),easy_trace=float(np.trace(ref.D[0])),
               symmetry_error=float(np.max(abs(D-D.swapaxes(-1,-2)))),cholesky_error=float(np.max(abs(truth.D[:2]-D))),
               eigenvalues=spectra[:,::-1].tolist(),min_eigenvalues=spectra[:,0].tolist(),
               rank4_fraction=(spectra[:,-4:].sum(1)/trace).tolist(),rank4_gap=(spectra[:,-4]-spectra[:,-5]).tolist(),
               coordinate_variances=D.diagonal(axis1=-2,axis2=-1).tolist(),spectrum_max_difference=float(np.max(abs(spectra[0]-spectra[1]))),
               distance=float(np.linalg.norm(D[0]-D[1])),leading_angles_deg=np.sort(np.degrees(subspace_angles(*U[:,:,-4:]))).tolist(),
               visit_variance_range=np.c_[var.min(1),var.max(1)].tolist(),
               variance_ab_max=float(np.max(abs(var[0]-var[1]))),
               marginal_ab_max=float(np.max(abs(m[:,0]-m[:,1]))),
               pca_variance_ab_max=float(np.max(abs(var_target[0]-var_target[1]))),
               pca_marginal_ab_max=float(np.max(abs(m_target[:,0]-m_target[:,1]))),
               latent_trajectory_contrast_norm=float(np.linalg.norm(kernel[0]-kernel[1])),
               D_A=D[0].tolist(),D_B=D[1].tolist(),Z=Z.tolist(),visit_marginals=m.tolist(),pca_visit_marginals=m_target.tolist())
    return truth,target,audit


def metadata(rep,pilot,cal):
    return dict(rep=rep,config_sha256=digest(SPEC),data_seed=cal["confirmation_seeds"][rep-1],
                test_seed=pilot["test_seeds"][rep-1],init_seed=pilot["init_seeds"][rep-1],
                fit_seed=pilot["sample_seeds"][rep-1]+903719,
                test_integration_seed=pilot["test_oracle_seed_base"]+100003*rep,
                train_integration_seed=cal["integration_seed"]["confirmation"]+100003*rep)


def paired_data(meta,pilot,truth):
    tr,y=easy.simulate_easy(meta["data_seed"],pilot["train_n"],truth)
    te,yt=easy.simulate_easy(meta["test_seed"],pilot["test_n"],truth)
    archive=Path("results/easy-mle-pilot")/f"rep-{meta['rep']:02d}"/"posteriors.npz"
    with np.load(archive) as old:
        if not np.array_equal(y,old["train_y"]) or not np.array_equal(yt,old["test_y"]):
            raise ArithmeticError("Latent class draws differ from Easy.")
    return tr,y,te,yt


def checked(path,meta):
    value=read(path)
    if value["meta"]!=meta:
        raise ValueError(f"Mismatched cached record {path}")
    return value


def data_hashes(d,y,t,z):
    return {s:hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
            for s,x in (("train_y",y),("test_y",z),("train_response",d.y),("test_response",t.y))}


def fit_worker(meta,pilot,core,truth,target,folder):
    final=folder/"fit.json"
    if final.exists():
        checked(final,meta)
        return
    prof=easy.Profiler(folder,pilot["audit_profile_interval_seconds"])
    log=easy.log_function(folder,prof)
    log(dict(kind="attempt_start",meta=meta))
    try:
        with prof.phase("simulation"):
            train,y,test,yt=paired_data(meta,pilot,truth)
        policy=Precision(train,read(BASE_CONFIG))
        cp=folder/"checkpoint-fit.json"
        if cp.exists():
            saved=checked(cp,meta)
            p,run=fitted(saved["p"]),saved["run"]
            log(dict(kind="restored_fit_checkpoint"))
        else:
            with prof.phase("initialization"):
                initial=initialize(train,4,4,meta["init_seed"],core["initialization"])
                atomic_json(folder/"checkpoint-initial.json",as_dict(initial))
            with prof.phase("optimization"):
                p,run=fit(train,initial,policy,core,meta["fit_seed"],log)
                atomic_json(cp,dict(meta=meta,p=as_dict(p),run=run))
        cp=folder/"checkpoint-certificate.json"
        if cp.exists():
            audit=checked(cp,meta)["audit"]
            log(dict(kind="restored_audit_checkpoint"))
        else:
            with prof.phase("fixed_endpoint_audit"):
                audit=finish(p,policy,core,meta["fit_seed"],log,run["moves"])
                atomic_json(cp,dict(meta=meta,audit=audit))
        with prof.phase("mle_assessment"):
            order=audit["likelihood"]["hermite"][-1]["order"]
            a,b=policy.hermite(p,order),policy.hermite(p,order,d=test)
            perm=alignment(y,a["tau"])
            aligned=p.take(perm)
            pars=easy.assess_parameters(train,truth,target,aligned)
            dense_off=~np.eye(train.q,dtype=bool)
            off_true,off_fit=truth.D[:,dense_off],aligned.D[:,dense_off]
            pars["offdiag_relative"]=float(np.mean(np.linalg.norm(off_fit-off_true,axis=1)/np.linalg.norm(off_true,axis=1)))
            pars["offdiag_corr"]=[float(np.corrcoef(x,z)[0,1]) for x,z in zip(off_true,off_fit)]
            a_tau,b_tau=a["tau"][:,perm],b["tau"][:,perm]
            arrays=dict(train_y=y,test_y=yt,train_response=train.y,test_response=test.y,train_mle=a_tau,test_mle=b_tau)
            np.savez_compressed(folder/"mle-posterior.npz",**arrays)
        payload=dict(meta=meta,rep=meta["rep"],status="complete",p=as_dict(p),aligned=as_dict(aligned),
                     truth=as_dict(truth),target=as_dict(target),parameters=pars,alignment=perm.tolist(),
                     assessment=dict(train=dict(mle=easy.metrics(y,a_tau,a["ll"])),test=dict(mle=easy.metrics(yt,b_tau,b["ll"]))),
                     run=run,**audit)
    except Exception:
        payload=dict(meta=meta,status="error",error=traceback.format_exc())
        log(dict(kind="error",error=payload["error"]))
    payload.update(profile=prof.close(),machine=easy.machine())
    atomic_json(final if payload["status"]=="complete" else folder/"failure.json",payload)
    if payload["status"]=="error":
        raise RuntimeError(payload["error"])
    print(f"rep {meta['rep']} certified={payload['certificate']['certified']} test ARI={payload['assessment']['test']['mle']['ari']:.4f}",flush=True)


class LazyNodes:
    """Use the original Rule objective with subject-local nodes and bounded storage."""
    def __init__(self,t,correction,mode,root,r):
        self.t,self.correction,self.mode,self.root,self.r=t,correction,mode,root,r
        self.logdet=np.log(np.diagonal(root,axis1=-2,axis2=-1)).sum(-1)
        self.last=None

    def get(self,ix):
        if self.last is None or ix!=self.last[0]:
            u=self.mode[ix,None,:]+self.t@self.root[ix].swapaxes(-2,-1)
            offset=(self.logdet[ix,None]-.5*(u*u).sum(-1)-.5*self.r*np.log(2*np.pi)+self.correction)
            self.last=(ix,u,offset)
        return self.last


class LazyView:
    def __init__(self,nodes,which):
        self.nodes,self.which=nodes,which

    def __getitem__(self,ix):
        return self.nodes.get(ix)[self.which]


def rqmc(d,p,power,seed):
    """Same Sobol points, proposal geometry, weights, reductions and batch size as Rule."""
    start=perf_counter()
    r=p.A.shape[-1]
    s=np.clip(qmc.Sobol(r+1,scramble=True,seed=seed).random_base2(power),1e-14,1-1e-14)
    t=ndtri(s[:,:r])*np.sqrt(DF/chdtri(DF,s[:,r:]))
    tlog=gammaln((DF+r)/2)-gammaln(DF/2)-r/2*np.log(DF*np.pi)
    tlog-=.5*(DF+r)*np.log1p((t*t).sum(-1)/DF)
    correction=-tlog-np.log(len(t))
    rule=Rule.__new__(Rule)
    rule.d=d
    rule.mass_reducer=binary_mass
    rule.M=len(t)
    rule.batch=max(1,min(80,int(1_000_000/(rule.M*d.y.shape[1]))))
    rule.u,rule.offset=[],[]
    for b,w in zip(*predictors(d,p)):
        mode,root,_=mode_geometry(d,b,w)
        nodes=LazyNodes(t,correction,mode,root,r)
        rule.u.append(LazyView(nodes,1))
        rule.offset.append(LazyView(nodes,2))
    out=rule.evaluate(p)
    out["log"]=dict(power=power,seed=seed,ll=out["ll"],min_ess=float(out["ess"].min()),
                    p01_ess=float(np.quantile(out["ess"],.01)),seconds=perf_counter()-start)
    return out


def sobol_oracle(d,p,seed,powers,plan,log):
    previous=None
    history=[]
    for power in powers:
        runs=[rqmc(d,p,power,seed+101*power+j) for j in (0,1)]
        current=dict(tau=np.mean([x["tau"] for x in runs],axis=0),ll=float(np.mean([x["ll"] for x in runs])))
        checks=dict(independent=easy.prior.check(d,*runs,plan))
        if previous is not None:
            checks["previous_budget"]=easy.prior.check(d,current,previous,plan)
        row=dict(power=power,runs=[x["log"] for x in runs],checks=checks)
        history.append(row)
        log(row)
        if previous is not None and all(x["passed"] for x in checks.values()):
            return current,dict(history=history,passed=True,chosen_power=power)
        previous=current
    return current,dict(history=history,passed=False,chosen_power=power)


def pca_oracle(d,p,seed,plan,log):
    low,high=[easy.prior.evaluate(d,p,seed,order=o) for o in plan["pca_orders"]]
    history=[]
    for power in (12,13,14,15):
        a=rqmc(d,p,power,seed+811+power)
        checks=dict(hermite=easy.prior.check(d,high,low,plan),independent=easy.prior.check(d,high,a,plan))
        row=dict(hermite=[low["log"],high["log"]],rqmc=a["log"],checks=checks)
        history.append(row)
        log(row)
        if all(x["passed"] for x in checks.values()):
            break
    return high,dict(history=history,passed=all(x["passed"] for x in checks.values()),chosen_hermite=plan["pca_orders"][-1])


def oracle_worker(meta,pilot,plan,truth,target,folder,probe):
    final=folder/("rank-probe.json" if probe else "oracle.json")
    if final.exists():
        checked(final,meta)
        return
    start=perf_counter()
    d,y,t,z=paired_data(meta,pilot,truth)
    hashes=data_hashes(d,y,t,z)
    results,precision,seconds,arrays={},{},{},{}
    for phase,ds,labels in (("train",d,y),("test",t,z)):
        seed=meta[f"{phase}_integration_seed"]
        results[phase],precision[phase],seconds[phase]={},{},{}
        candidates=[(f"rank{r}",Params(truth.pi,truth.beta,loadings(truth.D,r))) for r in plan["rank_probe_ranks"]] if probe else [
            ("full",truth),("pca",target)]
        for name,p in candidates:
            tick=perf_counter()
            path=folder/f"{phase}-{name}.jsonl"
            log=easy.prior.logger(path)
            if name=="pca":
                val,audit=pca_oracle(ds,p,seed,plan,log)
            else:
                power=plan["rqmc_powers"]["rank_probe" if probe else "full"]
                val,audit=sobol_oracle(ds,p,seed,power,plan,log)
            arrays[f"{phase}_{name}"]=val["tau"]
            results[phase][name]=easy.metrics(labels,val["tau"],val["ll"])
            precision[phase][name]=audit
            seconds[phase][name]=perf_counter()-tick
    np.savez_compressed(final.with_suffix(".npz"),**arrays)
    atomic_json(final,dict(meta=meta,assessment=results,precision=precision,seconds=seconds,
                           data_hashes=hashes,wall_seconds=perf_counter()-start,peak_rss_bytes=peak_rss()))
    print(f"rep {meta['rep']} {'rank probe' if probe else 'Oracle'}, {perf_counter()-start:.1f}s",flush=True)


def peak_rss():
    from sample_size_pilot import rss_peak
    return rss_peak()


def launch(stage,pilot,jobs):
    def worker(rep):
        folder=ROOT/f"rep-{rep:02d}"
        folder.mkdir(parents=True,exist_ok=True)
        with (folder/f"{stage}-process.log").open("a") as stream:
            code=subprocess.run([sys.executable,__file__,stage,"--rep",str(rep)],stdout=stream,stderr=stream).returncode
        print(stage,rep,code,flush=True)
        return code
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        codes=[f.result() for f in as_completed([pool.submit(worker,r) for r in pilot["replicates"]])]
    if any(codes):
        raise SystemExit(1)


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage",choices=("fit","oracle","rank-probe","verify"))
    cli.add_argument("--rep",type=int)
    args=cli.parse_args()
    plan,pilot,cal,core=settings()
    truth,target,audit=inputs()
    ROOT.mkdir(parents=True,exist_ok=True)
    with threadpool_limits(limits=1):
        if args.stage=="verify":
            atomic_json(ROOT/"design.json",audit)
            meta=metadata(1,pilot,cal)
            d,_,_,_=paired_data(meta,pilot,truth)
            d=d.take(slice(0,11))
            for p in (truth,target):
                a=rqmc(d,p,9,1234)
                b=easy.prior.evaluate(d,p,1234,power=9)
                if abs(a["ll"]-b["ll"])>1e-10 or np.max(abs(a["tau"]-b["tau"]))>1e-12:
                    raise ArithmeticError("Streaming Oracle differs from the original integration rule.")
            print("Matrix, Fourier alignment, paired labels and streaming integral checks passed.",flush=True)
        elif args.rep is None:
            if args.stage=="rank-probe":
                oracles=[read(ROOT/f"rep-{i:02d}"/"oracle.json") for i in pilot["replicates"]]
                gaps={s:float(np.mean([r["assessment"][s]["full"]["ari"]-r["assessment"][s]["pca"]["ari"] for r in oracles]))
                      for s in ("train","test")}
                trigger=max(gaps.values())>=plan["rank_probe_trigger_ari"]
                atomic_json(ROOT/"rank-decision.json",dict(triggered=trigger,ari_gaps=gaps,threshold=plan["rank_probe_trigger_ari"]))
                if not trigger:
                    print("Rank-6/8 Oracle diagnostic not triggered.",flush=True)
                    return
            launch(args.stage,pilot,plan["fit_workers"] if args.stage=="fit" else plan["oracle_workers"])
        else:
            if args.rep not in pilot["replicates"]:
                raise ValueError("Replicate outside the prespecified cohort.")
            meta=metadata(args.rep,pilot,cal)
            folder=ROOT/f"rep-{args.rep:02d}"
            folder.mkdir(parents=True,exist_ok=True)
            if args.stage=="fit":
                fit_worker(meta,pilot,core,truth,target,folder)
            else:
                oracle_worker(meta,pilot,plan,truth,target,folder,args.stage=="rank-probe")


if __name__=="__main__":
    main()
