"""Reproducible factorial contrasts with independently seeded replicates."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
import json
from pathlib import Path
from time import perf_counter
import traceback

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.stats import t
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

from diagnostics import compare
from mcem import Budget, fit
from model import initialize, integrate, loadings, Params, simulate


def alignment(y, probabilities):
    hard = probabilities.argmax(1)
    if probabilities.shape[1] != 4:
        return None
    counts = np.zeros((4, 4), dtype=int)
    np.add.at(counts, (y, hard), 1)
    return linear_sum_assignment(-counts)[1]


def class_metrics(y, tau, permutation):
    pred = tau.argmax(1)
    out = dict(ari=adjusted_rand_score(y,pred), nmi=normalized_mutual_info_score(y,pred))
    if permutation is None:
        counts = np.zeros((4, tau.shape[1]), dtype=int)
        np.add.at(counts, (y, pred), 1)
        out["confusion_native"] = counts.tolist()
        return out
    tau = tau[:, permutation]
    hard = tau.argmax(1)
    counts = np.zeros((4,4), dtype=int)
    np.add.at(counts, (y, hard), 1)
    cube = tau.reshape(-1, 2, 2)
    return dict(out, accuracy=float(np.mean(y == hard)), misclassification=float(np.mean(y != hard)),
                fixed=float(np.mean(y//2 == cube.sum(2).argmax(1))),
                covariance=float(np.mean(y%2 == cube.sum(1).argmax(1))),
                brier=float(np.square(tau-np.eye(4)[y]).sum(1).mean()), confusion=counts.tolist())


def recovery(d, truth, estimated):
    r = estimated.A.shape[-1]
    approx = loadings(truth.D, r)
    target = approx@approx.swapaxes(-2, -1)
    ae, V = np.linalg.eigh(truth.D)
    _, H = np.linalg.eigh(estimated.D)
    res = []
    for k, diff in enumerate(estimated.D-truth.D):
        c0 = (d.z @ truth.D[k] @ d.z.swapaxes(-1,-2))
        c1 = (d.z @ diff @ d.z.swapaxes(-1,-2))
        mask = d.mask[:,:,None] & d.mask[:,None,:]
        c0, c1 = ((c*mask).reshape(d.n,-1) for c in (c0,c1))
        # Equal subject weight after normalizing by the number of visit pairs.
        pairs = d.mask.sum(1)**2
        normal = np.linalg.norm(truth.D[k])
        distance = None
        angles = None
        if (r == d.q or ae[k,-r]-ae[k,-r-1] > 1e-10) and np.linalg.matrix_rank(estimated.D[k]) == r:
            U, W = V[k, :, -r:], H[k, :, -r:]
            distance = float(np.linalg.norm(U@U.T-W@W.T)/np.sqrt(2*r))
            angles = np.degrees(np.arccos(np.clip(np.linalg.svd(U.T@W,compute_uv=False),0,1))).tolist()
        res.append(dict(rel_D=float(np.linalg.norm(diff)/normal),
                        truncation=float(np.linalg.norm(target[k]-truth.D[k])/normal),
                        target_dist=float(np.linalg.norm(estimated.D[k]-target[k])/normal),
                        longitudinal=float(np.sqrt(np.sum((c1*c1).sum(1)/pairs)/
                                                   np.sum((c0*c0).sum(1)/pairs))),
                        subspace=distance, angles=angles))
    return res


def learned_metrics(d, labels, truth, test, true_test, estimate, seed, tau=None, evaluate=None):
    if evaluate is None:
        ref = integrate(d, estimate, 8, seed)
        test_ref = integrate(test, estimate, 8, seed+1)
    else:
        ref = evaluate(d,estimate,seed)
        test_ref = evaluate(test,estimate,seed+1)
    prob = ref["tau"] if tau is None else tau
    perm = alignment(labels, prob)
    out = dict(**class_metrics(labels, prob, perm), train_ll=ref["ll"], test_ll=test_ref["ll"],
               test_logscore=test_ref["ll"]/test.n,
               bic=-2*ref["ll"]+np.log(d.n)*((len(estimate.pi)-1)+len(estimate.pi)*(
               d.x.shape[-1]+d.q*estimate.A.shape[-1]-estimate.A.shape[-1]*(estimate.A.shape[-1]-1)//2)),
               test=class_metrics(true_test, test_ref["tau"], perm))
    aligned = estimate.take(perm) if perm is not None else estimate
    out.update(beta=aligned.beta.tolist(), D=aligned.D.tolist(), pi=aligned.pi.tolist(),
               A=aligned.A.tolist(), label_permutation=perm.tolist() if perm is not None else None)
    if perm is not None:
        cov = recovery(d, truth, aligned)
        out.update(beta_error=(aligned.beta-truth.beta).tolist(), pi_error=(aligned.pi-truth.pi).tolist(),
                   beta_rmse=float(np.sqrt(np.mean((aligned.beta-truth.beta)**2))),
                   pi_rmse=float(np.sqrt(np.mean((aligned.pi-truth.pi)**2))),
                   covariance_recovery=cov)
        for metric in cov[0]:
            if metric != "angles":
                val = [row[metric] for row in cov if row[metric] is not None]
                out[metric] = float(np.mean(val)) if val else None
    return out


def oracle_metrics(d, labels, par, seed, power, audit):
    start = perf_counter()
    a = integrate(d, par, power, seed)
    row = class_metrics(labels, a["tau"], np.arange(4))
    row.update(ll=a["ll"], runtime=perf_counter()-start, qmc_points=2**power,
               ess_p01=float(np.quantile(a["ess"], .01)), ess_min=float(a["ess"].min()))
    if audit:
        b = integrate(d, par, power+1, seed+101)
        row.update(qmc_mae=float(abs(a["tau"]-b["tau"]).mean()),
                   qmc_disagree=float(np.mean(a["tau"].argmax(1)!=b["tau"].argmax(1))),
                   qmc_dll_per_subject=abs(a["ll"]-b["ll"])/d.n)
    return row


def atomic_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False)+"\n")
    tmp.replace(path)


def run(job):
    scenario, rep, method, config = job
    ident = f"{scenario}-{rep:02d}-{method}"
    path = Path(f"results/runs/{ident}.json")
    options = dict(config["defaults"], **config["scenarios"][scenario])
    r, K = options.pop("r"), options.pop("K")
    n = options["n"]
    ds, ts, init_seed, mc, ev = [int(x) for x in
        np.random.SeedSequence([config["seed_base"], rep]).generate_state(5)]
    info = dict(scenario=scenario, replicate=rep, method=method, settings=dict(options, r=r,K=K),
                seeds=dict(data=ds, test=ts, init=init_seed, mc=mc, evaluate=ev))
    if path.exists():
        previous = json.loads(path.read_text())
        matching = all(previous[k]==info[k] for k in ("settings","seeds"))
        matching &= all(previous.get("budget",config["budget"]).get(k)==v
                        for k,v in config["budget"].items())
        if not matching:
            raise ValueError(f"{path} belongs to a different numerical experiment.")
        return ident, "cached"
    try:
        d, labels, truth = simulate(ds, **options)
        test, ytest, _ = simulate(ts, **dict(options,n=config["test_n"]))
        info["true_D"], info["true_beta"] = truth.D.tolist(), truth.beta.tolist()
        if method == "mcem":
            for name, p in (("oracle_full",truth),
                            ("oracle_rank",Params(truth.pi, truth.beta, loadings(truth.D,r)))):
                info[name] = oracle_metrics(d, labels, p, ev, config["oracle_power"],
                                            rep == 0 and scenario in ("main","tail","q20","poisson","nb"))
        start = perf_counter()
        if method.startswith("vb"):
            from vb import variational_fit
            ini = initialize(d, K, r, init_seed, 0)
            estimate, tau, aux, draws = variational_fit(d, ini, mc, scale=.35 if method=="vb_tight" else .65)
            elapsed = perf_counter()-start
            metrics = learned_metrics(d, labels, truth, test, ytest, estimate, ev, tau)
            perm = metrics["label_permutation"]
            theta_beta, theta_A, theta_pi = [v[:,perm] for v in draws]
            true_target = loadings(truth.D,r)
            intervals = {}
            for name, sample, target in (
                ("beta",theta_beta,truth.beta),("pi",theta_pi,truth.pi),
                ("D_full",theta_A@theta_A.swapaxes(-1,-2),truth.D),
                ("D_pca",theta_A@theta_A.swapaxes(-1,-2),true_target@true_target.swapaxes(-1,-2))):
                lo, hi = np.quantile(sample,[.05,.95],axis=0)
                intervals[name] = dict(coverage=float(np.mean((target>=lo)&(target<=hi))),
                                       width=float(np.mean(hi-lo)), lower=lo.tolist(), upper=hi.tolist())
            info.update(metrics=metrics, fit_runtime=elapsed, variational=aux, intervals=intervals)
        else:
            budget = Budget(**config["budget"])
            budget = replace(budget, adaptive=method!="fixed", rb=method!="raw",
                             informed=method!="prior")
            info["budget"] = vars(budget)
            attempts = []
            for s in range(config["starts"]):
                # Explicit seed offsets keep starts matched across methods.
                s_init, s_mc = (init_seed+s)%(2**32), (mc+s)%(2**32)
                init = initialize(d,K,r,s_init,s)
                p, trace = fit(d, init, s_mc, budget, checkpoints=(rep==0 and scenario=="main"))
                stat = class_metrics(labels, integrate(d, init, 6, ev)["tau"], None)
                trace.update(initial_pi=init.pi.tolist(), init_seed=s_init, sample_seed=s_mc,
                             initial_ari=stat["ari"])
                attempts.append((p, trace))
            best = int(np.argmax([h["likelihood"] for _, h in attempts]))
            estimate = attempts[best][0]
            info.update(selected=best, starts=[h for _,h in attempts], fit_runtime=perf_counter()-start,
                        metrics=learned_metrics(d,labels,truth,test,ytest,estimate,ev))
            if rep == 0 and scenario == "main" and method == "mcem":
                info["diagnostics"] = [compare(d, initialize(d,K,r,init_seed+best,best),mc,"initial"),
                                       compare(d, estimate, mc+100,"final")]
        atomic_json(path, info)
        return ident, "done", round(info["fit_runtime"],2)
    except Exception:
        info["failure"] = traceback.format_exc()
        atomic_json(Path(f"logs/{ident}-failure.json"), info)
        return ident, info["failure"]


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--jobs", type=int, default=5)
    cli.add_argument("--group", choices=["primary","sensitivity","comparison","all"], default="all")
    cli.add_argument("--config", default="configs/study.json")
    args = cli.parse_args()
    config = json.loads(Path(args.config).read_text())
    Path("results/runs").mkdir(exist_ok=True, parents=True)
    specs = []
    if args.group in ("primary","all"):
        specs += [("main",r,"mcem") for r in range(config["primary_reps"])]
    if args.group in ("comparison","all"):
        specs += [("main",r,m) for r in range(config["comparison_reps"])
                  for m in ("vb","vb_tight","fixed","raw","prior")]
    if args.group in ("sensitivity","all"):
        specs += [(s,r,"mcem") for r in range(config["sensitivity_reps"])
                  for s in config["scenarios"] if s!="main"]
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        futures = [pool.submit(run,(*spec,config)) for spec in specs]
        for f in as_completed(futures):
            print(*f.result(), flush=True)


if __name__ == "__main__":
    main()
