"""Matched continuation from the six failed Guarded PX validation checkpoints."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
from time import perf_counter
import traceback

import numpy as np

from adaptive_mcem import adaptive_fit, fitted, pq_diagnostics
from convergence_reference import Chart, Rule, as_dict, cov_change, residuals
from guarded_validation import CONFIG as BASE_CONFIG, ROOT as BASE, Precision, final_diagnosis, history
from joint_information import check_difference, curvature_record, louis, scaled_information
from model import initialize, simulate
from study import atomic_json, learned_metrics

CONFIG = Path("configs/joint_validation.json")
ROOT = Path("results/joint-validation")


def read(path):
    return json.loads(path.read_text())


def logger(path):
    def write(item):
        with path.open("a") as handle:
            handle.write(json.dumps(item,allow_nan=False)+"\n")
    return write


def high_values(audit):
    return [audit["hermite"][-1],*audit["rqmc"][-2:]]


def matched_ok(result,target,lim):
    rows = high_values(result)
    return bool(result["trusted"] and min(x["ll"] for x in rows)>=target and
                max(x["invariant"] for x in rows)<lim["legacy_score"])


def observed_update(d,p,policy,cfg,seed,write,remaining,target,stop_after=None):
    start = perf_counter()
    settings = cfg["newton"]
    moves = []
    status = "Newton update budget exhausted"
    for iteration in range(1,settings["max_updates"]+1):
        if perf_counter()-start>=remaining:
            status = "wall-clock budget exhausted"
            break
        chart = Chart(p)
        p = chart.decode(chart.initial)
        rule = Rule(d,p,0,0,hermite=settings["order"],mass_reducer=policy.mass)
        ll,g,complete,missing = louis(d,p,chart,rule)
        scale,h = scaled_information(complete,missing)
        z, basis = np.linalg.eigh(h)
        floor = max(settings["absolute_eigen_floor"],settings["relative_eigen_floor"]*z[-1])
        step = (basis @ ((basis.T @ (g/scale))/np.maximum(z,floor)))/scale
        step *= min(1.,settings["radius"]/max(1e-14,np.linalg.norm(step)))
        derivative = float(g@step)
        trial = dict(iteration=iteration,gradient_norm=float(np.linalg.norm(g)),
                     spectrum=[float(z[0]),float(z[-1])],floored=int((z<floor).sum()),
                     predicted_linear=derivative,ll_proposal_rule=ll,
                     elapsed=perf_counter()-start)
        write(dict(kind="newton_direction",**trial))
        accepted = False
        for j in range(settings["max_backtracks"]):
            if perf_counter()-start>=remaining:
                status = "wall-clock budget exhausted"
                break
            length = 2.**(-j)
            new = chart.decode(chart.initial+length*step)
            feasible = new.pi.min()>.002 and np.linalg.svd(new.A,compute_uv=False).min()>1e-6
            if feasible:
                order = settings["check_order"]
                old_eval = policy.hermite(p,order)
                new_eval = policy.hermite(new,order)
                gain = new_eval["ll"]-old_eval["ll"]
                armijo = gain>max(0.,settings["armijo"]*length*derivative)
                checks = policy.check(d,p,new,seed+iteration*301+17*j) if armijo else []
            else:
                gain, armijo, checks = None, False, []
            accepted = bool(checks and checks[-1]["accepted"])
            write(dict(kind="newton_trial",iteration=iteration,backtrack=j,scale=length,
                       feasible=bool(feasible),armijo=bool(armijo),check_rule_gain=gain,
                       guards=checks,accepted=accepted,elapsed=perf_counter()-start))
            if accepted:
                ev = policy.evaluate(new)
                move = dict(kind="newton_accepted",iteration=iteration, p=as_dict(new),
                            ll=ev["ll"],score=residuals(d,new,ev),cov_change=cov_change(p,new),
                            numerical_move=policy.audit_move(p,new),elapsed=perf_counter()-start)
                moves.append(move)
                write(move)
                p = new
                break
        if not accepted:
            if status!="wall-clock budget exhausted":
                status = "observed ascent unresolved"
            break
        limit = policy.cfg["thresholds"]
        if stop_after is not None:
            if stop_after(moves[-1],gain):
                status = "joint stopping screen"
                break
            continue
        near = (moves[-1]["ll"]>=target+settings["probe_likelihood_gap"] if target is not None
                else (gain<d.n*limit["recent_q_gain_per_subject"] and
                      moves[-1]["score"]["invariant"]<limit["legacy_score"]))
        if near and moves[-1]["cov_change"]<limit["recent_covariance_change"]:
            status = "entered target neighborhood"
            break
    return p,dict(status=status,trajectory=moves,time=perf_counter()-start)


def block_probe(rep):
    """Postfit attribution of a single local direction at an archived checkpoint."""
    cfg,base = read(CONFIG),read(BASE_CONFIG)
    old = read(BASE/f"pxsquare-{rep:02d}.json")
    curvature = read(ROOT/f"curvature-{rep:02d}.json")["information"][-1]
    opts = history(rep,"main")["settings"].copy()
    del opts["K"],opts["r"]
    d,_,_ = simulate(old["data_seed"],**opts)
    chart = Chart(fitted(old["p"]))
    p = chart.decode(chart.initial)
    policy = Precision(d,base)
    g = np.asarray(curvature["score"])
    scale,h = scaled_information(np.asarray(curvature["complete"]),np.asarray(curvature["missing"]))
    start_loading = len(p.pi)-1+p.beta.size
    start_beta = len(p.pi)-1
    reduced = h.copy()
    reduced[start_beta:start_loading,start_loading:] = 0.
    reduced[start_loading:,start_beta:start_loading] = 0.
    cfg_n = cfg["newton"]
    floor = max(cfg_n["absolute_eigen_floor"],
                cfg_n["relative_eigen_floor"]*np.linalg.eigvalsh(h)[-1])
    seed = old["seed"]+852011
    result = {}
    for mode,matrix in (("joint",h),("beta_loading_cross_zeroed",reduced)):
        vals, vecs = np.linalg.eigh(matrix)
        s = (vecs@((vecs.T@(g/scale))/np.maximum(vals,floor)))/scale
        s *= min(1.,cfg_n["radius"]/max(np.linalg.norm(s),1e-14))
        points = []
        for j in range(cfg_n["max_backtracks"]):
            fraction = 2.**(-j)
            new = chart.decode(chart.initial+fraction*s)
            out = policy.audit_move(p,new)
            observed = out["checks"][-1]["gain"]
            checks = policy.check(d,p,new,seed+17*j) if observed>.015 else []
            passed = bool(checks and checks[-1]["accepted"])
            points.append(dict(fraction=fraction,numerical=out,guards=checks,accepted=passed,
                               loading_movement=cov_change(p,new)))
            if passed:
                break
        result[mode] = dict(linear_gain=float(g@s),full_quadratic_prediction=float(
            g@s-.5*(scale*s)@h@(scale*s)),trials=points)
    path = ROOT/f"posthoc-cross-{rep:02d}.json"
    atomic_json(path,dict(rep=rep,seed=seed,protocol_sha256=hashlib.sha256(CONFIG.read_bytes()).hexdigest(),
                          comparison=result))
    return str(path)


def terminal_probe(rep):
    """Check the local Newton endpoint when the subsequent PX ascent is unresolved."""
    base = read(BASE_CONFIG)
    fit = read(ROOT/f"joint-{rep:02d}.json")
    opts = history(rep,"main")["settings"].copy()
    del opts["K"],opts["r"]
    d,_,_ = simulate(fit["data_seed"],**opts)
    chart = Chart(fitted(fit["p"]))
    p = chart.decode(chart.initial)
    policy = Precision(d,base)
    audits = []
    for order in (5,7):
        rule = Rule(d,p,0,0,hermite=order,mass_reducer=policy.mass)
        ll,g,c,m = louis(d,p,chart,rule)
        audits.append(dict(order=order,ll=ll,grad=float(np.linalg.norm(g)),
                           **curvature_record(p,c,m)))
    path = ROOT/f"posthoc-terminal-{rep:02d}.json"
    atomic_json(path,dict(rep=rep,protocol_sha256=fit["protocol_sha256"],audits=audits,
                          stochastic_stop=fit["status"],final_accuracy=fit["final_accuracy"]))
    return str(path)


def crossing(policy,trail,target,seed,known_final=None):
    lim = policy.cfg["thresholds"]
    for t in trail:
        if t["ll"]<target-.6 or t["score"]["invariant"]>=lim["legacy_score"]*1.2:
            continue
        p = fitted(t["p"])
        approx = policy.hermite(p,7,True)
        if approx["ll"]<target-.15 or residuals(policy.d,p,approx)["invariant"]>=lim["legacy_score"]:
            continue
        a = known_final if t is trail[-1] and known_final is not None else policy.endpoint(p,seed+int(t["iteration"]))
        if matched_ok(a,target,lim):
            return dict(iteration=t["iteration"],seconds=t["elapsed"],stage=t["stage"],
                        conservative_ll=min(x["ll"] for x in high_values(a)),audit=a)
    return None


def run(rep,method):
    cfg,base = read(CONFIG),read(BASE_CONFIG)
    assert hashlib.sha256(BASE_CONFIG.read_bytes()).hexdigest()==cfg["parent_protocol_sha256"]
    path = ROOT/f"{method}-{rep:02d}.json"
    if path.is_file():
        return str(path)
    write = logger(path.with_suffix(".jsonl"))
    start = perf_counter()
    original = history(rep,"main")
    guarded = read(BASE/f"pxsquare-{rep:02d}.json")
    assert guarded["data_seed"]==original["seeds"]["data"] and not guarded["diagnosis"]["certified"]
    assert guarded["diagnosis"]["numerical"] and guarded["diagnosis"]["reference_stationary"]
    seed = guarded["seed"]+420017
    meta = dict(rep=rep,method=method,seed=seed,data_seed=guarded["data_seed"],
                protocol_sha256=hashlib.sha256(CONFIG.read_bytes()).hexdigest(),
                checkpoint_sha256=hashlib.sha256((BASE/f"pxsquare-{rep:02d}.json").read_bytes()).hexdigest())
    write(dict(kind="config",**meta))
    try:
        options = original["settings"].copy()
        K,r = options.pop("K"),options.pop("r")
        d,labels,truth = simulate(meta["data_seed"],**options)
        policy = Precision(d,base)
        p = fitted(guarded["p"])
        ref = guarded["reference"]
        lim = base["thresholds"]
        target = max(x["ll"] for x in high_values(ref))-d.n*lim["reference_gap_per_subject"]
        if method=="curvature":
            chart = Chart(p)
            p = chart.decode(chart.initial)
            results = []
            for order in (5,7):
                rule = Rule(d,p,0,0,hermite=order,mass_reducer=policy.mass)
                ll,g,c,m = louis(d,p,chart,rule)
                direction = chart.grad(rule.evaluate(p,True))
                np.testing.assert_allclose(g,direction,atol=5e-9,rtol=0)
                row = dict(order=order,ll=ll,score_difference=float(np.max(abs(g-direction))),
                           finite_difference=check_difference(p,chart,rule,g,c-m,seed),
                           complete=c.tolist(),missing=m.tolist(),score=g.tolist(),
                           **curvature_record(p,c,m))
                assert max(x["hessian_max"] for x in row["finite_difference"]["directions"])<2e-5
                results.append(row)
                write(dict(kind="information",**row))
            atomic_json(path,dict(**meta,information=results,seconds=perf_counter()-start))
            return str(path)
        trail = []
        optimization = perf_counter()
        pxrun, joint, initial_px = None, None, None
        def stage_log(stage):
            def emit(row):
                item = dict(row,stage=stage,elapsed=perf_counter()-optimization)
                write(item)
                if row["kind"] in ("accepted","newton_accepted"):
                    trail.append(item)
            return emit
        clock_budget = cfg["optimization_seconds"]
        if method=="cold_joint":
            rec = original["starts"][0]
            p = initialize(d,K,r,rec["init_seed"],0)
            init_cfg = dict(base,iterations=cfg["cold_demo"]["initial_px_updates"])
            def slow(traj,recent):
                window = traj[-lim["stable_updates"]:]
                return (len(window)==lim["stable_updates"] and
                        all(x["numerical_move"]["consistent"] and
                            abs(x["numerical_move"]["checks"][-1]["gain"])<
                            d.n*lim["recent_q_gain_per_subject"] for x in window) and
                        window[-1]["score"]["invariant"]<lim["legacy_score"])
            p,initial_px = adaptive_fit(d,p,init_cfg,seed,"pxmcem",stage_log("initial PX"),
                                        policy=policy,max_seconds=clock_budget,stop_after=slow)
        warm_moves_valid = all(t["numerical_move"]["consistent"] for t in trail)
        if method in ("joint","cold_joint"):
            # Stop at accepted states. A failed Newton line-search leaves the state intact.
            p,joint = observed_update(d,p,policy,cfg,seed+2001,stage_log("joint likelihood"),
                                      max(0,clock_budget-(perf_counter()-optimization)),
                                      None if method=="cold_joint" else target)
            verify = dict(base,iterations=cfg["newton"]["verify_px_updates"])
            p,pxrun = adaptive_fit(d,p,verify,seed+50001,"pxmcem",stage_log("final PX"),
                                   policy=policy,max_seconds=max(0,clock_budget-(perf_counter()-optimization)))
        else:
            c = dict(base,iterations=cfg["iterations"])
            p,pxrun = adaptive_fit(d,p,c,seed,method,stage_log("stochastic continuation"),
                                   policy=policy,max_seconds=clock_budget)
        optimization_seconds = perf_counter()-optimization
        snap = dict(**meta,p=as_dict(p),trail=trail,stochastic=pxrun,joint=joint,initial_px=initial_px,
                    optimization_seconds=optimization_seconds,target=target)
        atomic_json(ROOT/f"checkpoint-{method}-{rep:02d}.json",snap)
        terminal = policy.endpoint(p,seed+19230)
        chains = pq_diagnostics(d,p,base,seed+90713)
        cert = final_diagnosis(pxrun,terminal,ref,chains,d.n,lim)
        accepted_moves_ok = warm_moves_valid and all(t["numerical_move"]["consistent"] for t in trail)
        cert["moves_ok"] = bool(accepted_moves_ok)
        cert["certified"] = bool(cert["certified"] and accepted_moves_ok)
        final_seconds = perf_counter()-optimization
        first = crossing(policy,trail,target,seed+70921,terminal)
        test,yt,_ = simulate(original["seeds"]["test"],**dict(options,n=120))
        def eval_fn(dd,pa,s):
            return policy.hermite(pa,9,d=dd)
        recovery = learned_metrics(d,labels,truth,test,yt,p,seed,evaluate=eval_fn)
        atomic_json(path,dict(**snap,status=pxrun["status"],first=first,endpoint=terminal,
                              final_accuracy=matched_ok(terminal,target,lim),
                              diagnosed_seconds=final_seconds,total_seconds=perf_counter()-start,
                              certificate=cert,terminal_chains=chains,recovery=recovery))
        return str(path)
    except Exception:
        atomic_json(path,dict(**meta,status="error",error=traceback.format_exc(),
                              total_seconds=perf_counter()-start))
        return str(path)+" FAILED"


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("group",choices=["comparison","baselines","joint","curvature","cold",
                                         "cross-probe","terminal-probe"])
    parser.add_argument("--jobs",type=int,default=3)
    parser.add_argument("--rep",type=int,action="append")
    a = parser.parse_args()
    cfg = read(CONFIG)
    ROOT.mkdir(parents=True,exist_ok=True)
    method_list = {"comparison":cfg["methods"],"baselines":cfg["methods"][:2],
                   "joint":["joint"],"curvature":["curvature"],"cold":["cold_joint"],
                   "cross-probe":[],"terminal-probe":[]}[a.group]
    reps = a.rep or ([cfg["cold_demo"]["replicate"]] if a.group=="cold" else cfg["replicates"])
    if any(rep not in cfg["replicates"] for rep in reps):
        parser.error("replicate outside the frozen validation set")
    with ProcessPoolExecutor(max_workers=a.jobs) as pool:
        probes = {"cross-probe":block_probe,"terminal-probe":terminal_probe}
        futures = ([pool.submit(probes[a.group],rep) for rep in reps] if a.group in probes else
                   [pool.submit(run,rep,method) for rep in reps for method in method_list])
        for future in as_completed(futures):
            print(future.result(),flush=True)
