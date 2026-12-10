"""Frozen hybrid and endpoint certificate on archived validation datasets."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
from pathlib import Path
from time import perf_counter
import traceback

import numpy as np

from adaptive_mcem import adaptive_fit, fitted
from convergence_reference import as_dict, moving_reference
from endpoint_certificate import curvature, deterministic, judge, terminal_chains
from guarded_validation import CONFIG as BASE_CONFIG, ROOT as GUARDED, Precision, history
from joint_validation import CONFIG as JOINT_CONFIG, ROOT as JOINT, high_values, logger, observed_update, read
from model import initialize, simulate
from study import atomic_json, learned_metrics

CONFIG = Path("configs/endpoint_certificate.json")
STUDY = Path("configs/study.json")
ROOT = Path("results/fixed-endpoint")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def protocol():
    cfg = read(CONFIG)
    for path,key in ((BASE_CONFIG,"base_sha256"),(JOINT_CONFIG,"joint_sha256"),(STUDY,"study_sha256")):
        if digest(path)!=cfg[key]:
            raise ValueError(f"Frozen protocol dependency changed: {path}")
    return cfg


def load_data(rep,scenario):
    archive = history(rep,scenario)
    opts = archive["settings"].copy()
    K,r = opts.pop("K"),opts.pop("r")
    d,y,truth = simulate(archive["seeds"]["data"],**opts)
    return archive,d,y,truth,opts,K,r


def finish(p,policy,cfg,seed,write,moves,ref=None):
    d = policy.d
    fixed,raw,psi = deterministic(d,p,policy,cfg,seed+129,write)
    info = curvature(d,p,policy,cfg["information_orders"])
    write(dict(kind="information",**info))
    endpoint = policy.endpoint(p,seed+821)
    write(dict(kind="endpoint_likelihood",**endpoint))
    chains = terminal_chains(d,p,raw,psi,fixed["maps"][-1]["q_gain"],policy,cfg,seed+7327,write)
    # This local benchmark never supplies an optimizer state.
    if ref is None:
        ref_time = perf_counter()
        polished,_ = moving_reference(d,p,cfg["reference_stages"],
            lambda x:write(dict(kind="reference_optimizer",**x)),mass_reducer=policy.mass)
        ref = policy.endpoint(polished,seed+9179)
        write(dict(kind="reference_likelihood",elapsed=perf_counter()-ref_time,p=as_dict(polished),**ref))
    result = judge(d,p,endpoint,ref,fixed,info,chains,moves,policy.cfg["thresholds"])
    return dict(certificate=result,deterministic=fixed,information=info,likelihood=endpoint,
                chains=chains,reference=ref)


def fit(d,p,policy,cfg,seed,write):
    started = perf_counter()
    lim = policy.cfg["thresholds"]
    def switch(traj,recent):
        window = traj[-lim["stable_updates"]:]
        return (len(window)==lim["stable_updates"] and
                all(t["numerical_move"]["consistent"] and
                    abs(t["numerical_move"]["checks"][-1]["gain"])<
                    d.n*lim["recent_q_gain_per_subject"] for t in window) and
                window[-1]["score"]["invariant"]<lim["legacy_score"])
    px = dict(policy.cfg,iterations=cfg["px_updates"])
    p,initial = adaptive_fit(d,p,px,seed,"pxmcem",lambda x:write(dict(phase="PX",**x)),
                             policy=policy,max_seconds=cfg["px_seconds"],stop_after=switch)
    def stop(move,gain):
        return (move["score"]["invariant"]<lim["legacy_score"] and
                move["cov_change"]<cfg["newton_small_covariance"] and
                gain<d.n*cfg["newton_small_gain_per_subject"])
    newton = read(JOINT_CONFIG)
    newton["newton"]["max_updates"] = cfg["newton_updates"]
    remaining = max(0.,cfg["optimization_seconds"]-(perf_counter()-started))
    p,joint = observed_update(d,p,policy,newton,seed+19871,
                              lambda x:write(dict(phase="joint Newton",**x)),remaining,None,
                              stop_after=stop)
    moves = all(x["numerical_move"]["consistent"] for x in initial["trajectory"]+joint["trajectory"])
    return p,dict(optimization_seconds=perf_counter()-started,starting=initial,
                  joint=joint,moves=moves)


def run(rep,scenario,method):
    cfg,base = protocol(),read(BASE_CONFIG)
    root = ROOT if scenario=="main" else ROOT/scenario
    root.mkdir(parents=True,exist_ok=True)
    ident = f"{method}-{rep:02d}"
    path = root/f"{ident}.json"
    if path.exists():
        if read(path)["protocol_sha256"]!=digest(CONFIG):
            raise ValueError(f"Existing result uses a different protocol: {path}")
        return str(path)
    meta = dict(rep=rep,scenario=scenario,method=method,protocol_sha256=digest(CONFIG))
    write = logger(path.with_suffix(".jsonl"))
    started = perf_counter()
    try:
        row,d,y,truth,opts,K,r = load_data(rep,scenario)
        seed = int(row["starts"][cfg["initialization"]]["sample_seed"])+903719
        meta.update(data_seed=row["seeds"]["data"],test_seed=row["seeds"]["test"],seed=seed,
                    init_seed=row["starts"][cfg["initialization"]]["init_seed"])
        write(dict(kind="config",**meta))
        policy = Precision(d,base)
        retrospective = method!="hybrid"
        ref = None
        if retrospective:
            earlier = read(JOINT/f"{method}-{rep:02d}.json")
            archived = read(GUARDED/f"pxsquare-{rep:02d}.json")
            ref = archived["reference"]
            p = fitted(earlier["p"])
            old_status = earlier["certificate"]
            run = dict(optimization_seconds=earlier["optimization_seconds"],
                       moves=old_status["moves_ok"])
            if method=="joint":
                q = earlier["stochastic"]["attempts"][-1]
                run["last_rejected_stochastic"] = dict(q_lower=q["q_lower"],q_upper=q["q_upper"],
                    q_gain=q["q_gain"],mcse=q["mcse"],cov_change=q["cov_change"],
                    numerical=q["observed_guard"],draws=q["draws_per_chain"])
                # Compare the actual final rejected update with the Newton-only endpoint.
                end = earlier["joint"]["trajectory"][-1]["p"]
                run["last_accepted_px_after_newton"] = len(earlier["stochastic"]["trajectory"])
                p = fitted(end)
            write(dict(kind="historical_record",old_certificate=old_status,**run))
        else:
            p = initialize(d,K,r,meta["init_seed"],cfg["initialization"])
            p,run = fit(d,p,policy,cfg,seed,write)
            old_status = None
        atomic_json(root/f"checkpoint-{ident}.json",dict(**meta,p=as_dict(p),run=run))
        audit = finish(p,policy,cfg,seed,write,run["moves"],ref)
        seconds = perf_counter()-started
        if not retrospective:
            test,yt,_ = simulate(meta["test_seed"],**dict(opts,n=read(STUDY)["test_n"]))
            order = audit["likelihood"]["hermite"][-1]["order"]
            def evaluator(dd,pa,s):
                return policy.hermite(pa,order,d=dd)
            recovery = learned_metrics(d,y,truth,test,yt,p,seed,evaluate=evaluator)
        else:
            recovery = None
        atomic_json(path,dict(**meta,p=as_dict(p),run=run,historical_certificate=old_status,
                              seconds=seconds,recovery=recovery,**audit))
        return str(path)
    except Exception:
        atomic_json(path,dict(**meta,error=traceback.format_exc(),seconds=perf_counter()-started))
        return str(path)+" FAILED"


def jobs(group,cfg):
    if group in ("probe","retrospective"):
        names = ["joint"] if group=="probe" else cfg["methods"][:2]
        return [(r,"main",m) for r in cfg["retrospective_replicates"] for m in names]
    if group=="validation":
        return [(r,"main","hybrid") for r in cfg["validation_replicates"]]
    summary = read(ROOT/"summary.json")
    if summary["protocol_sha256"]!=digest(CONFIG) or not summary["rollout"]["authorized"]:
        raise SystemExit("The frozen validation gate did not authorize rollout.")
    study = read(STUDY)
    primary = [(r,"main","hybrid") for r in range(study["primary_reps"])
               if r not in cfg["validation_replicates"]]
    sensitivity = [(r,s,"hybrid") for r in range(study["sensitivity_reps"])
                   for s in cfg["sensitivity_scenarios"]]
    # Start both types of work early after the gate opens.
    return [item for i in range(max(len(primary),len(sensitivity)))
            for batch in (primary,sensitivity) for item in batch[i:i+1]]


if __name__=="__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("group",choices=["probe","retrospective","validation","rollout"])
    ap.add_argument("--jobs",type=int,default=4)
    ap.add_argument("--rep",type=int,action="append")
    a = ap.parse_args()
    ROOT.mkdir(parents=True,exist_ok=True)
    with ProcessPoolExecutor(max_workers=a.jobs) as pool:
        pending = [pool.submit(run,r,s,m) for r,s,m in jobs(a.group,protocol()) if not a.rep or r in a.rep]
        for future in as_completed(pending):
            print(future.result(),flush=True)
