"""Repeat the prior frozen protocol with analytic period-four and period-five covariances."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from functools import lru_cache
from importlib.util import module_from_spec,spec_from_file_location
from pathlib import Path
import subprocess
import sys
import traceback

import numpy as np
from scipy.linalg import subspace_angles, toeplitz
from model import Params, design, loadings
from threadpoolctl import threadpool_limits

from study import atomic_json
from validate_fixed_endpoint import digest,read

DIR = Path(__file__).resolve().parent
CONFIG = DIR/"config.json"
ROOT = Path("results/periodic-toeplitz-extension")
PARENT = DIR.parent/"toeplitz-pattern-comparison"
OLD = DIR.parent/"toeplitz-covariance-pilot"


def module(name,path):
    spec = spec_from_file_location(name,path)
    obj = module_from_spec(spec)
    spec.loader.exec_module(obj)
    return obj


parent = module("previous_toeplitz_runner",PARENT/"run.py")
inherited_settings = parent.settings()
dense,easy = parent.dense,parent.easy
PHASES,METHODS = parent.PHASES,parent.METHODS
score_with_recall = parent.score_with_recall


@lru_cache
def settings():
    inherited,pilot,cal,core = inherited_settings
    plan = inherited | read(CONFIG)
    if plan["periods"] != {"period4":4,"period5":5} or plan["replicates"] != inherited["replicates"]:
        raise ValueError("The specified cohort or covariance periods changed.")
    return plan,pilot,cal,core


def location(plan,scenario,rep=None):
    path = Path(plan["seed_archive"]) if scenario=="period3" else ROOT.parent/plan["scenarios"][scenario]
    return path if rep is None else path/f"rep-{rep:02d}"


def metadata(plan,scenario,rep):
    folder = location(plan,"period3",rep)
    source = read(folder/"fit.json")["meta"]
    if source != read(folder/"oracle.json")["meta"]:
        raise ValueError("Archived Period-3 fit and Oracle metadata differ.")
    return source | dict(config_sha256=digest(CONFIG),study_scenario=scenario,
                         paired_period3_sha256=source["config_sha256"])


def covariance(rho,trace,q,scenario):
    period = settings()[0]["periods"][scenario]
    h = np.arange(q)
    pos = (trace/q)*rho**h
    if period==4:
        cosine = np.array([1.,0.,-1.,0.])
    else:
        root5 = np.sqrt(5.)
        positive,negative = (root5-1)/4,-(root5+1)/4
        cosine = np.array([1.,positive,negative,negative,positive])
    return np.stack([toeplitz(pos*cosine[h%period]),toeplitz(pos)])




def inputs(scenario, plan, pilot, cal, preflight=False):
    q, r, T = (plan["dimensions"][x] for x in ("q", "r", "T"))
    rho = plan["rho"]
    D = covariance(rho, plan["trace"], q, scenario)
    eig, U = np.linalg.eigh(D)
    ranks = np.linalg.matrix_rank(D)
    if not (np.array_equal(D, D.swapaxes(-1,-2)) and np.all(eig > 0) and np.all(ranks == q)):
        raise ValueError(f"{scenario}: true covariance failed the SPD and full-rank check.")
    np.testing.assert_allclose(np.trace(D, axis1=1, axis2=2), plan["trace"], atol=1e-13, rtol=0)
    np.testing.assert_array_equal(D.diagonal(axis1=1, axis2=2), np.full((2,q), plan["trace"]/q))
    reference, _, _ = easy.parameter_inputs(pilot, cal)
    L = np.linalg.cholesky(D)
    truth = Params(reference.pi, reference.beta, L[[0,1,0,1]])
    target = Params(truth.pi,truth.beta,loadings(truth.D,r))
    np.testing.assert_allclose(truth.D, D[[0,1,0,1]], atol=1e-13, rtol=0)
    np.testing.assert_array_equal(truth.pi, np.full(4,.25))
    if not preflight:
        return truth,target
    time = (np.arange(T) + .37) / T
    X = design(time,q)
    Z = X[:,:q]
    historical = read(location(plan,"period3") / "design.json")
    np.testing.assert_array_equal(Z, historical["Z"])
    np.testing.assert_array_equal(X, historical["X"])
    np.testing.assert_array_equal(truth.beta, historical["truth"]["beta"])
    latent, latent_pca = Z@D@Z.T, Z@target.D[:2]@Z.T
    v, vp = [a.diagonal(axis1=-2,axis2=-1) for a in (latent,latent_pca)]
    mu = reference.beta[[0,2]]@X.T
    means = np.broadcast_to(mu[:,None,:], (2,2,T))
    variances = np.broadcast_to(v[None,:,:], means.shape)
    low, high = plan["marginal_orders"]
    marginals = easy.prior.gaussian_marginals
    m = marginals(means, variances, high)
    mp = marginals(means, vp[None,:,:], high)
    gh_error = float(np.max(np.abs(m - marginals(means, variances, low))))
    independent_error = parent.verify_quadrature(means, variances, m)
    if not max(gh_error, independent_error) < 1e-7:
        raise ArithmeticError(f"{scenario}: single-visit probability check failed ({gh_error:.2g}, {independent_error:.2g}).")
    return truth,target,dict(protocol_sha256=digest(CONFIG),coordinates=historical["coordinates"],rho=rho,
                truth=dense.as_dict(truth),target=dense.as_dict(target),D=D.tolist(),
                correlation=(D/(plan["trace"]/q)).tolist(),target_D=target.D[:2].tolist(),
                symmetry_max_error=float(np.max(abs(D-D.swapaxes(-1,-2)))),positive_definite=True,
                rank=ranks.tolist(),trace=np.trace(D,axis1=1,axis2=2).tolist(),
                eigenvalues=eig[:,::-1].tolist(),min_eigenvalues=eig[:,0].tolist(),
                condition_numbers=(eig[:,-1]/eig[:,0]).tolist(),rank4_gap=(eig[:,-r]-eig[:,-r-1]).tolist(),
                cumulative_fraction=(np.cumsum(eig[:,::-1],axis=1)/eig.sum(1)[:,None]).tolist(),
                leading_angles_deg=np.sort(np.degrees(subspace_angles(*U[:,:,-r:]))).tolist(),
                frobenius_distance=float(np.linalg.norm(D[0]-D[1])),
                longitudinal_covariance=latent.tolist(),pca_longitudinal_covariance=latent_pca.tolist(),
                latent_longitudinal_difference_norm=float(np.linalg.norm(latent[0]-latent[1])),
                visit_variance=v.tolist(),visit_variance_ab_max=float(np.max(abs(v[0]-v[1]))),
                marginal_probability=m.tolist(),pca_marginal_probability=mp.tolist(),
                marginal_ab_max_by_fixed=np.max(abs(m[:,0]-m[:,1]),axis=1).tolist(),
                marginal_ab_mean_by_fixed=np.mean(abs(m[:,0]-m[:,1]),axis=1).tolist(),
                marginal_gh_difference=gh_error,marginal_adaptive_difference=independent_error,
                visit_time=time.tolist(),X=X.tolist(),Z=Z.tolist())



def verify_scenario(plan,pilot,cal,scenario):
    truth,target,audit = inputs(scenario,plan,pilot,cal,preflight=True)
    previous = read(location(plan,"period3")/"design.json")
    archived = read(ROOT.parent/"enhanced-toeplitz-pilot"/"design.json")
    np.testing.assert_array_equal(audit["D"][1],previous["D"][1])
    np.testing.assert_array_equal(audit["D"][1],archived["D"][1])
    np.testing.assert_array_equal(audit["X"],previous["X"])
    np.testing.assert_array_equal(audit["Z"],previous["Z"])
    np.testing.assert_array_equal(audit["truth"]["beta"],previous["truth"]["beta"])
    h = np.abs(np.arange(10)[:,None]-np.arange(10)[None,:])
    zero_mask = np.stack([h%2==1,np.zeros_like(h,dtype=bool)]) if scenario=="period4" else np.zeros((2,10,10),bool)
    np.testing.assert_array_equal(np.array(audit["D"])==0,zero_mask)
    if np.any(np.asarray(audit["rank4_gap"])<=0):
        raise ValueError("The required rank-four eigenspace is ambiguous.")
    audit.update(theoretical_zero_mask=zero_mask.tolist(),truth_zero_rule=plan["truth_zero_rule"],
                 seeds=[metadata(plan,scenario,r) for r in plan["replicates"]],
                 inherited_config_sha256=digest(PARENT/"config.json"),period=plan["periods"][scenario])
    for rep,meta in zip(plan["replicates"],audit["seeds"]):
        train,y,test,yt = dense.paired_data(meta,pilot,truth)
        with np.load(location(plan,"period3",rep)/"mle-posterior.npz") as old:
            for data,labels,phase in ((train,y,"train"),(test,yt,"test")):
                np.testing.assert_array_equal(labels,old[f"{phase}_y"])
                shared = labels%2==1
                np.testing.assert_array_equal(data.y[shared],old[f"{phase}_response"][shared])
                np.testing.assert_array_equal(data.x[0],audit["X"])
                np.testing.assert_array_equal(data.z[0],audit["Z"])
    subset = train.take(slice(0,11))
    for parameters in (truth,target):
        reference = easy.prior.evaluate(subset,parameters,1234,power=9)
        streamed = dense.rqmc(subset,parameters,9,1234)
        np.testing.assert_allclose(reference["ll"],streamed["ll"],rtol=0,atol=1e-10)
        np.testing.assert_allclose(reference["tau"],streamed["tau"],rtol=0,atol=1e-12)
    old_value = easy.prior.evaluate(subset,target,1234,order=11)
    new_value = parent.streaming_hermite(subset,target,11)
    np.testing.assert_allclose(old_value["tau"],new_value["tau"],rtol=0,atol=1e-12)
    np.testing.assert_allclose(old_value["ll"],new_value["ll"],rtol=0,atol=1e-10)
    folder = location(plan,scenario)
    atomic_json(folder/"protocol.json",dict(plan,config_sha256=digest(CONFIG),parent_config_sha256=digest(PARENT/"config.json")))
    atomic_json(folder/"design.json",audit)
    print(scenario, "preflight passed", "minimum eigenvalues",audit["min_eigenvalues"],
          "rank-four fractions",[z[3] for z in audit["cumulative_fraction"]],flush=True)


def checked_design(plan,scenario):
    audit = read(location(plan,scenario)/"design.json")
    if audit["protocol_sha256"] != digest(CONFIG):
        raise ValueError("The design does not match this protocol.")
    if (location(plan,scenario)/"preflight-failure.json").exists():
        raise ValueError("Scenario has a recorded preflight failure.")
    return audit


def oracle_passed(plan,scenario):
    checked_design(plan,scenario)
    for rep in plan["replicates"]:
        final = dense.checked(location(plan,scenario,rep)/"oracle.json",metadata(plan,scenario,rep))
        if not all(final["precision"][p][m]["passed"] for p in PHASES for m in ("full","pca")):
            raise ValueError(f"{scenario} replicate {rep} did not pass Oracle precision.")


def launch(plan,stage):
    failures = []
    scenarios = []
    for scenario in plan["scenarios"]:
        try:
            checked_design(plan,scenario)
            if stage=="fit":
                oracle_passed(plan,scenario)
            scenarios.append(scenario)
        except Exception as exc:
            failures.append(f"{scenario}: {exc}")
    if stage=="fit":
        if failures:
            print("Excluded scenarios:",failures,flush=True)
        atomic_json(ROOT/"oracle-gate.json",dict(config_sha256=digest(CONFIG),eligible=scenarios,failed=failures))
    def worker(scenario,rep):
        folder = location(plan,scenario,rep)
        folder.mkdir(exist_ok=True)
        with (folder/f"{stage}-process.log").open("a") as log:
            subprocess.run([sys.executable,__file__,stage,"--scenario",scenario,"--rep",str(rep)],
                           stdout=log,stderr=log,check=True)
        dense.checked(folder/f"{stage}.json",metadata(plan,scenario,rep))
        return scenario,rep

    with ThreadPoolExecutor(max_workers=plan["workers"]) as pool:
        jobs = {pool.submit(worker,s,r):(s,r) for r in plan["replicates"] for s in scenarios}
        for future in as_completed(jobs):
            try:
                print(stage,*future.result(),"complete",flush=True)
            except Exception as exc:
                failures.append(f"{jobs[future]}: {exc}")
    if failures:
        print(stage, "issues", failures,flush=True)
        if stage=="fit":
            raise SystemExit(1)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage",choices=("verify","oracle","fit"))
    cli.add_argument("--scenario")
    cli.add_argument("--rep",type=int)
    args = cli.parse_args()
    plan,pilot,cal,core = settings()
    with threadpool_limits(limits=1):
        if args.stage=="verify":
            for s in plan["scenarios"]:
                try:
                    verify_scenario(plan,pilot,cal,s)
                except Exception:
                    error = traceback.format_exc()
                    atomic_json(location(plan,s)/"preflight-failure.json",dict(error=error,config_sha256=digest(CONFIG)))
                    print(error,flush=True)
        elif args.scenario is None:
            launch(plan,args.stage)
        else:
            s,r = args.scenario,args.rep
            if s not in plan["scenarios"] or r not in plan["replicates"]:
                raise ValueError("Run is outside the fixed cohort.")
            truth,target = inputs(s,plan,pilot,cal)
            audit = checked_design(plan,s)
            meta,folder = metadata(plan,s,r),location(plan,s,r)
            if args.stage=="oracle":
                parent.oracle_worker(meta,pilot,plan,truth,target,audit,folder)
            else:
                gate = read(ROOT/"oracle-gate.json")
                if gate["config_sha256"]!=digest(CONFIG) or s not in gate["eligible"]:
                    raise ValueError("Oracle gate did not pass.")
                dense.fit_worker(meta,pilot,core,truth,target,folder)


if __name__ == "__main__":
    main()
