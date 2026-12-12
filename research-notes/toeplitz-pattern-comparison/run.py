"""Run two paired Toeplitz pilots, gated by the original Oracle precision checks."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import numpy as np
from scipy.integrate import quad
from scipy.linalg import subspace_angles, toeplitz
from scipy.special import expit, logsumexp
from threadpoolctl import threadpool_limits

from model import Params, design, loadings
from study import atomic_json
from validate_fixed_endpoint import digest, read

DIR = Path(__file__).resolve().parent
CONFIG = DIR / "config.json"
ROOT = Path("results/toeplitz-pattern-comparison")
OLD = DIR.parent / "toeplitz-covariance-pilot"


def module(name, path):
    spec = spec_from_file_location(name, path)
    obj = module_from_spec(spec)
    spec.loader.exec_module(obj)
    return obj


old = module("original_toeplitz_runner", OLD / "run.py")
dense, easy = old.dense, old.easy
PHASES = ("train", "test")
METHODS = ("mle", "full", "pca", "marginal")


def location(plan, scenario, rep=None):
    base = ROOT.parent / plan["scenarios"][scenario]
    return base if rep is None else base / f"rep-{rep:02d}"


@lru_cache
def settings():
    plan = read(CONFIG)
    inherited, pilot, cal, core = old.settings()
    if plan["dimensions"] != inherited["dimensions"] or plan["replicates"] != inherited["replicates"]:
        raise ValueError("The replication cohort or design differs from the parent study.")
    for k in ("precision", "rqmc_powers", "pca_orders"):
        plan[k] = inherited[k]
    return plan, pilot, cal, core


def covariance(rho, trace, q, scenario):
    h = np.arange(q)
    sigma2 = trace / q
    positive = sigma2 * rho**h
    if scenario == "period3":
        # cos(2πh/3) is exactly 1 or −1/2 at integer h.
        a = positive * np.where(h % 3 == 0, 1.0, -0.5)
    else:
        a = sigma2 * (-rho)**h
    return np.stack([toeplitz(a), toeplitz(positive)])


def verify_quadrature(means, variances, approximation):
    def integrand(g, mu, sd):
        return expit(mu + sd*g) * np.exp(-g*g/2) / np.sqrt(2*np.pi)

    exact = np.array([quad(integrand, -12, 12, args=(mu, np.sqrt(v)), epsabs=2e-12, epsrel=2e-12)[0]
                      for mu, v in zip(means.ravel(), variances.ravel())]).reshape(means.shape)
    return float(np.max(np.abs(exact - approximation)))


def inputs(scenario, plan, pilot, cal, preflight=False):
    q, r, T = (plan["dimensions"][x] for x in ("q", "r", "T"))
    rho = old.settings()[0]["rho"] if scenario == "original" else plan["rho"]
    D = covariance(rho, plan["trace"], q, scenario)
    eig, U = np.linalg.eigh(D)
    ranks = np.linalg.matrix_rank(D)
    if not (np.array_equal(D, D.swapaxes(-1,-2)) and np.all(eig > 0) and np.all(ranks == q)):
        raise ValueError(f"{scenario}: true covariance failed the SPD and full-rank check.")
    np.testing.assert_allclose(np.trace(D, axis1=1, axis2=2), plan["trace"], atol=1e-13, rtol=0)
    np.testing.assert_array_equal(D.diagonal(axis1=1, axis2=2), np.full((2,q), plan["trace"]/q))
    if scenario != "period3":
        np.testing.assert_allclose(eig[0], eig[1], atol=1e-13, rtol=0)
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
    historical = read(Path(plan["original"]) / "design.json")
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
    independent_error = verify_quadrature(means, variances, m)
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


def metadata(plan, scenario, rep):
    folder = Path(plan["original"]) / f"rep-{rep:02d}"
    source = read(folder / "fit.json")["meta"]
    oracle = read(folder / "oracle.json")["meta"]
    if source != oracle:
        raise ValueError("Original fit and Oracle seed metadata differ.")
    return dict(source, config_sha256=digest(CONFIG), study_scenario=scenario,
                paired_toeplitz_sha256=source["config_sha256"])


def verify(plan,pilot,cal):
    all_designs = {}
    shared_b = {}
    for scenario in ("original",*plan["scenarios"]):
        truth,target,audit = inputs(scenario,plan,pilot,cal,preflight=True)
        seeds = []
        for rep in plan["replicates"]:
            meta = metadata(plan, scenario, rep)
            train,y,test,yt = dense.paired_data(meta,pilot,truth)
            training_indices = y % 2 == 1
            testing_indices = yt % 2 == 1
            with np.load(Path(plan["original"])/f"rep-{rep:02d}"/"mle-posterior.npz") as data:
                np.testing.assert_array_equal(y,data["train_y"])
                np.testing.assert_array_equal(yt,data["test_y"])
                if scenario == "original":
                    np.testing.assert_array_equal(train.y,data["train_response"])
                    np.testing.assert_array_equal(test.y,data["test_response"])
            for d in (train,test):
                np.testing.assert_array_equal(d.x[0],audit["X"])
                np.testing.assert_array_equal(d.z[0],audit["Z"])
            pair = [train.y[training_indices],test.y[testing_indices]]
            if scenario == "enhanced":
                shared_b[rep] = pair
            elif scenario == "period3":
                for a,b in zip(pair,shared_b[rep]):
                    np.testing.assert_array_equal(a,b)
            seeds.append(meta)
        subset = train.take(slice(0,11))
        for parameters in (truth,target):
            stream = dense.rqmc(subset,parameters,9,1234)
            reference = easy.prior.evaluate(subset,parameters,1234,power=9)
            np.testing.assert_allclose(stream["tau"],reference["tau"],atol=1e-12,rtol=0)
            np.testing.assert_allclose(stream["ll"],reference["ll"],atol=1e-10,rtol=0)
        audit["seeds"] = seeds
        all_designs[scenario] = audit
    np.testing.assert_array_equal(all_designs["enhanced"]["D"][1],all_designs["period3"]["D"][1])
    for scenario, audit in all_designs.items():
        folder = ROOT if scenario == "original" else location(plan,scenario)
        folder.mkdir(parents=True, exist_ok=True)
        atomic_json(folder/("original-design-recomputed.json" if scenario == "original" else "design.json"),audit)
        print(f"{scenario} preflight passed. Minimum eigenvalues {audit['min_eigenvalues']}, "
              f"rank-4 fractions {[v[3] for v in audit['cumulative_fraction']]}.",flush=True)


def score_with_recall(metrics):
    c = np.array(metrics["confusion"])
    return dict(metrics, recall=[float(c[k,k]/c[k].sum()) if c[k].sum() else None for k in range(len(c))])


def diagnostics(d, labels, seed, truth, audit, plan):
    """Marginal composite classifier and exact class-of-covariance rule on b."""
    from sklearn.metrics import adjusted_rand_score

    generated, normal, _ = easy.prior.rng_pair(seed,truth,d.n,d.y.shape[1],d.q)
    np.testing.assert_array_equal(generated,labels)
    b = (truth.A[labels] @ normal[...,None])[...,0]
    marginals = np.asarray(audit["marginal_probability"]).reshape(4,-1)
    if not np.all(d.mask):
        raise ValueError("Expected the original complete design.")
    logjoint = d.y @ np.log(marginals).T + (1-d.y) @ np.log1p(-marginals).T + np.log(truth.pi)
    marginal = logsumexp(logjoint,axis=1)
    tau = np.exp(logjoint-marginal[:,None])

    L = truth.A[:2]
    white = np.stack([np.linalg.solve(v,b.T).T for v in L],axis=1)
    logdensity = -.5*np.square(white).sum(-1) - np.log(np.diagonal(L,axis1=1,axis2=2)).sum(-1)
    logprior = np.log(truth.pi.reshape(2,2).sum(axis=0))
    joint_b = logdensity + logprior
    tau_b = np.exp(joint_b-logsumexp(joint_b,axis=1,keepdims=True))
    pred = tau_b.argmax(1)
    group = labels % 2
    latent = score_with_recall(dict(covariance=float(np.mean(group == pred)),
                                   covariance_ari=float(adjusted_rand_score(group,pred)),
                                   confusion=easy.prior.confusion(group,pred,2),
                                   brier=float(np.square(tau_b-np.eye(2)[group]).sum(1).mean()),
                                   entropy=float(-(tau_b*np.log(np.maximum(tau_b,1e-300))).sum(1).mean())))
    return score_with_recall(easy.metrics(labels,tau,marginal.sum())),latent,tau,tau_b,b


def streaming_hermite(d,p,order):
    from scipy.special import roots_hermitenorm

    nodes,masses = roots_hermitenorm(order)
    r = p.A.shape[-1]
    ids = np.indices((order,)*r).reshape(r,-1).T
    t = nodes[ids]
    correction = np.log(masses[ids]).sum(1) + .5*np.square(t).sum(1)
    rule = dense.Rule.__new__(dense.Rule)
    rule.d,rule.mass_reducer,rule.M = d,dense.binary_mass,len(t)
    rule.batch = max(1,min(80,1_000_000//(rule.M*d.y.shape[1])))
    rule.u,rule.offset = [],[]
    for b,w in zip(*dense.predictors(d,p)):
        mode,root,_ = dense.mode_geometry(d,b,w)
        provider = dense.LazyNodes(t,correction,mode,root,r)
        rule.u.append(dense.LazyView(provider,1))
        rule.offset.append(dense.LazyView(provider,2))
    return rule.evaluate(p)


def fallback(d,p,seed,plan,name,initial,log):
    initial_audit = dict(initial)
    if name == "full":
        powers = plan["rqmc_powers"]["full"][-1:] + plan["oracle_rqmc_fallback_powers"]
        result, audit = dense.sobol_oracle(d,p,seed,powers,plan,log)
        return result,dict(audit,initial=initial_audit)
    previous_order = None
    for low,high in plan["oracle_hermite_fallback_pairs"]:
        a = b if previous_order == low else streaming_hermite(d,p,low)
        b = streaming_hermite(d,p,high)
        previous_order = high
        h = easy.prior.check(d,b,a,plan)
        for power in (15,16,17,18):
            c = dense.rqmc(d,p,power,seed+811+power)
            checks = dict(hermite=h,independent=easy.prior.check(d,b,c,plan))
            row = dict(hermite=[dict(hermite=low,ll=a["ll"]),dict(hermite=high,ll=b["ll"])],
                       rqmc=c["log"],checks=checks)
            initial["history"].append(row)
            log(row)
            if all(v["passed"] for v in checks.values()):
                return b,dict(initial,passed=True,chosen_hermite=high)
            if not h["passed"]:
                break
    return b,dict(initial,passed=False,chosen_hermite=high)


def oracle_worker(meta,pilot,plan,truth,target,audit,folder,diagnostics_only=False):
    if not diagnostics_only:
        result_path = folder/"oracle.json"
        old_path = folder/"oracle-initial.json"
        if result_path.exists():
            cached = dense.checked(result_path,meta)
            if all(a["passed"] for p in cached["precision"].values() for a in p.values()):
                return
            if not old_path.exists():
                atomic_json(old_path,cached)
    start = perf_counter()
    train,y,test,yt = dense.paired_data(meta,pilot,truth)
    pairs = dict(train=(train,y,"data_seed"),test=(test,yt,"test_seed"))
    hashes = dense.data_hashes(train,y,test,yt)
    results, precision, seconds, gaussian, arrays = {},{},{},{},{}
    for phase,(d,labels,simulation_seed) in pairs.items():
        seed = meta[f"{phase}_integration_seed"]
        marginal,latent,tau,tau_b,b = diagnostics(d,labels,meta[simulation_seed],truth,audit,plan)
        results[phase], gaussian[phase], precision[phase], seconds[phase] = {"marginal":marginal},latent,{},{}
        arrays.update({f"{phase}_marginal":tau,f"{phase}_latent":tau_b,f"{phase}_b":b})
        if diagnostics_only:
            continue
        for name,p in (("full",truth),("pca",target)):
            checkpoint = folder/f"{phase}-{name}-checkpoint.json"
            values = checkpoint.with_suffix(".npz")
            tick = perf_counter()
            if checkpoint.is_file() and values.is_file():
                saved = dense.checked(checkpoint,meta)
                a = saved["audit"]
                with np.load(values) as f:
                    val = dict(tau=f["tau"],ll=float(f["ll"]))
            else:
                log = easy.prior.logger(folder/f"{phase}-{name}.jsonl")
                args = (d,p,seed,plan,log)
                if name == "full":
                    val,a = dense.sobol_oracle(d,p,seed,plan["rqmc_powers"]["full"],plan,log)
                else:
                    val,a = dense.pca_oracle(*args)
                np.savez_compressed(values,tau=val["tau"],ll=val["ll"])
                atomic_json(checkpoint,dict(meta=meta,audit=a))
            if not a["passed"]:
                log = easy.prior.logger(folder/f"{phase}-{name}-precision-extension.jsonl")
                val,a = fallback(d,p,seed,plan,name,a,log)
            arrays[f"{phase}_{name}"] = val["tau"]
            results[phase][name] = score_with_recall(easy.metrics(labels,val["tau"],val["ll"]))
            precision[phase][name] = a
            seconds[phase][name] = perf_counter()-tick
    result_path = folder/("original-diagnostics.json" if diagnostics_only else "oracle.json")
    np.savez_compressed(result_path.with_suffix(".npz"),**arrays)
    atomic_json(result_path,dict(meta=meta,assessment=results,gaussian=gaussian,precision=precision,
                                 seconds=seconds,data_hashes=hashes,wall_seconds=perf_counter()-start,
                                 peak_rss_bytes=dense.peak_rss()))
    if not diagnostics_only:
        failed = [f"{p}/{m}" for p,v in precision.items() for m,a in v.items() if not a["passed"]]
        if failed:
            raise ArithmeticError(f"{meta['study_scenario']} replicate {meta['rep']} Oracle precision failed: {failed}")


def checked_design(plan,scenario):
    path = ROOT/"original-design-recomputed.json" if scenario=="original" else location(plan,scenario)/"design.json"
    audit = read(path)
    if audit["protocol_sha256"] != digest(CONFIG):
        raise ValueError("Preflight and run configuration hashes differ.")
    return audit


def verify_gate(plan):
    for scenario in plan["scenarios"]:
        checked_design(plan,scenario)
        for rep in plan["replicates"]:
            oracle = dense.checked(location(plan,scenario,rep)/"oracle.json",metadata(plan,scenario,rep))
            if not all(oracle["precision"][p][m]["passed"] for p in PHASES for m in ("full","pca")):
                raise ArithmeticError(f"Blocking all fits because {scenario} #{rep} failed Oracle precision.")
    atomic_json(ROOT/"oracle-gate.json",dict(config_sha256=digest(CONFIG),passed=True,scenarios=list(plan["scenarios"]),
                                           replicates=plan["replicates"]))


def launch(stage,plan):
    if stage == "fit":
        verify_gate(plan)
    def worker(job):
        scenario,rep=job
        folder=location(plan,scenario,rep)
        folder.mkdir(parents=True,exist_ok=True)
        with (folder/f"{stage}-process.log").open("a") as log:
            subprocess.run([sys.executable,__file__,stage,"--scenario",scenario,"--rep",str(rep)],
                           stdout=log,stderr=log,check=True)
        dense.checked(folder/f"{stage}.json",metadata(plan,scenario,rep))
        print(f"{stage} {scenario} #{rep} complete",flush=True)

    jobs=[(s,r) for r in plan["replicates"] for s in plan["scenarios"]]
    with ThreadPoolExecutor(max_workers=plan[f"{stage}_workers"]) as pool:
        list(pool.map(worker,jobs))
    if stage == "oracle":
        verify_gate(plan)


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage",choices=("verify","oracle","fit","original-diagnostics"))
    cli.add_argument("--scenario")
    cli.add_argument("--rep",type=int)
    args=cli.parse_args()
    plan,pilot,cal,core=settings()
    with threadpool_limits(limits=1):
        if args.stage == "verify":
            verify(plan,pilot,cal)
        elif args.stage == "original-diagnostics":
            scenario="original"
            audit=checked_design(plan,scenario)
            truth,target=inputs(scenario,plan,pilot,cal)
            for rep in plan["replicates"]:
                folder=ROOT/f"original-rep-{rep:02d}"
                folder.mkdir(exist_ok=True)
                oracle_worker(metadata(plan,scenario,rep),pilot,plan,truth,target,audit,folder,True)
        elif args.scenario is None:
            launch(args.stage,plan)
        else:
            scenario,rep=args.scenario,args.rep
            if scenario not in plan["scenarios"] or rep not in plan["replicates"]:
                raise ValueError("Run must be in the locked cohort.")
            audit=checked_design(plan,scenario)
            truth,target=inputs(scenario,plan,pilot,cal)
            folder=location(plan,scenario,rep)
            meta=metadata(plan,scenario,rep)
            if args.stage == "fit":
                # The public entry point validates all six, including the other scenario.
                if read(ROOT/"oracle-gate.json")["config_sha256"] != digest(CONFIG):
                    raise ValueError("Missing validated Oracle gate for this protocol.")
                dense.fit_worker(meta,pilot,core,truth,target,folder)
            else:
                oracle_worker(meta,pilot,plan,truth,target,audit,folder)


if __name__ == "__main__":
    main()
