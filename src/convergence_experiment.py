"""Run the fixed-data convergence attribution and retained MCEM comparisons."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from convergence_reference import (Rule, as_dict, aligned, audit, cov_change, fit_reference,
                                   m_step, moving_reference, reduce, residuals)
from followup import read
from mcem import Kernel, batch_se, m_objective, q_delta
from model import initialize
from study import atomic_json

OUT = Path("results/convergence")


def data(rep,s):
    row,d,_,_,archived,K,r,_ = read(rep)
    rec = row["starts"][s]
    return row,d,initialize(d,K,r,rec["init_seed"],s),rec,archived


def logger(path):
    path.write_text("")
    def write(row):
        with path.open("a") as f:
            f.write(json.dumps(row,allow_nan=False)+"\n")
    return write


def refs(rep,s,cfg):
    path = OUT/f"ref-{rep}-{s}.json"
    if path.exists():
        return str(path)
    row,d,init,rec,archived = data(rep,s)
    seed = int(9113+53*rep+17*s)
    write = logger(path.with_suffix(".jsonl"))
    start = perf_counter()
    before = audit(d,init,[9,11],seed)
    write(dict(initial_audit=before))
    p,reftrace = fit_reference(d,init,cfg["reference_stages"],seed,write)
    estimates = audit(d,p,cfg["audit_powers"],seed+133)
    diagnostic = dict(rep=rep,start=s,init_seed=rec["init_seed"],data_seed=row["seeds"]["data"],
                      p=as_dict(p),initial_audit=before,audit=estimates,trace=reftrace,
                      archived_ll=rec["likelihood"],time=perf_counter()-start)
    atomic_json(path,diagnostic)
    return str(path)


def deterministic(rep,s,cfg,method):
    path = OUT/f"{method}-{rep}-{s}.json"
    if path.exists():
        return str(path)
    row,d,p,rec,_ = data(rep,s)
    write = logger(path.with_suffix(".jsonl"))
    seed = 26011+53*rep+17*s
    start = perf_counter()
    traces = []
    steps = 4 if method=="em4" else 45
    for i in range(cfg["qem_sweeps"]):
        rule = Rule(d,p,cfg["qem_power"],seed)
        v = rule.evaluate(p,derivative=True,posterior=True)
        e,psi,metrics = m_step(d,p,rule.u,v["weights"],steps,method=="pxem")
        new = aligned(p,reduce(e,psi))
        check = Rule(d,new,10,seed+55).evaluate(new,derivative=True)
        trace = dict(iteration=i+1,old_ll=v["ll"],audited_ll=check["ll"],
                     cov_change=cov_change(p,new),stationarity=residuals(d,new,check),
                     elapsed=perf_counter()-start,**metrics)
        traces.append(trace)
        write(trace)
        p = new
    atomic_json(path,dict(method=method,rep=rep,start=s,data_seed=row["seeds"]["data"],
                          init_seed=rec["init_seed"],p=as_dict(p),trace=traces,
                          audit=audit(d,p,[10,11],seed+163),time=perf_counter()-start))
    return str(path)


def refined(rep,s,cfg):
    path = OUT/f"ghref-{rep}-{s}.json"
    if path.exists():
        return str(path)
    row,d,p,rec,_ = data(rep,s)
    seed = 26971+53*rep+17*s
    write = logger(path.with_suffix(".jsonl"))
    start = perf_counter()
    p,trace = moving_reference(d,p,cfg["moving_reference_stages"],write)
    check = audit(d,p,cfg["audit_powers"],seed)
    gh = Rule(d,p,0,0,hermite=9).evaluate(p,derivative=True)
    atomic_json(path,dict(rep=rep,start=s,seed=seed,init_seed=rec["init_seed"],
                 data_seed=row["seeds"]["data"],audit=check,trace=trace,p=as_dict(p),
                 gh=dict(order=9,ll=gh["ll"],**residuals(d,p,gh)),time=perf_counter()-start))
    return str(path)


def attribution(rep,cfg):
    row,d,_,rec,p = data(rep,cfg["detailed_start"])
    if row["selected"]!=cfg["detailed_start"]:
        raise ValueError("Archived checkpoint must be from the preregistered start.")
    p = p.take(np.argsort(row["metrics"]["label_permutation"]))
    seed = row["seeds"]["mc"]+805
    kernel = Kernel(d,p)
    rule = Rule(d,p,10,seed+3)
    ref = rule.evaluate(p,derivative=True,posterior=True)
    paths = {}
    for m in (12,48,128):
        u,w,*_ = kernel.sample(np.random.default_rng(seed+m),m,burn=20)
        v,wv,*_ = kernel.sample(np.random.default_rng(seed+m+200),256,burn=40)
        for it in (4,45):
            new,_,mstat = m_step(d,p,[u]*len(p.pi),w,it)
            diff = q_delta(d,v,wv,p,new)
            exact_q = 0.
            for k,(uk,wk) in enumerate(zip(rule.u,ref["weights"])):
                exact_q += wk.sum()*np.log(new.pi[k]/p.pi[k])
                for i in range(0,d.n,32):
                    ix = slice(i,i+32)
                    ds = d.take(ix)
                    exact_q += (m_objective(ds,uk[ix],wk[ix],new.beta[k],new.A[k]).sum()
                              -m_objective(ds,uk[ix],wk[ix],p.beta[k],p.A[k]).sum())
            orig = q_delta(d,v[:,:m],wv[:,:,:m],p,new)
            validation_se = batch_se(orig)
            paths[f"{m}-{it}"] = dict(q_exact=float(exact_q),q_validation=float(diff.mean()),
                         q_mcse=batch_se(diff,16),legacy_gain=float(orig.mean()),legacy_se=validation_se,
                         legacy_accept=bool(orig.mean()>1.645*validation_se),
                         observed_gain=rule.evaluate(new)["ll"]-ref["ll"],**mstat)
    is_glm,_,check = m_step(d,p,rule.u,ref["weights"],45)
    full = Rule(d,is_glm,11,seed+8).evaluate(is_glm,derivative=True)
    atomic_json(OUT/f"checkpoint-{rep}.json",dict(rep=rep,seed=seed,
                qmc_score=residuals(d,p,ref),ll=ref["ll"],paths=paths,
                deterministic=dict(gain=full["ll"]-ref["ll"],**check)))
    return f"checkpoint {rep}"


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("task",choices=["references","refine","attribution","mcem","acceleration","ecme",
                                    "defer-unused-comparisons"])
    cli.add_argument("--jobs",type=int,default=4)
    cli.add_argument("--config",default="configs/convergence.json")
    args = cli.parse_args()
    cfg = json.loads(Path(args.config).read_text())
    OUT.mkdir(parents=True,exist_ok=True)
    if args.task=="defer-unused-comparisons":
        # Do not disturb an already started fit or overwrite an experiment result.
        secondary = [(0,1,"pxmcem")]+[(1,s,m) for s in cfg["starts"]
                                      for m in ("mcem","pxmcem")]
        for rep,start,method in secondary:
            name = OUT/f"{method}-{rep}-{start}.json"
            if name.with_suffix(".jsonl").exists():
                continue
            try:
                with name.open("x") as f:
                    json.dump(dict(deferred=True,rep=rep,start=start,method=method,
                        reason="Secondary cold-start fit deferred after the diagnostic "
                               "revealed persistent covariance noise at the provisional draw schedule."),f)
                    f.write("\n")
            except FileExistsError:
                continue
            print("Deferred before launch:",name,flush=True)
        return
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        if args.task=="references":
            jobs = [pool.submit(refs,r,s,cfg) for r in cfg["replicates"] for s in cfg["starts"]]
        elif args.task=="refine":
            jobs = [pool.submit(refined,r,s,cfg) for r in cfg["replicates"] for s in cfg["starts"]]
        elif args.task=="attribution":
            jobs = [pool.submit(attribution,r,cfg) for r in cfg["replicates"]]
            jobs += [pool.submit(deterministic,r,cfg["detailed_start"],cfg,method)
                     for r in cfg["replicates"] for method in ("em4","em","pxem")]
        else:
            from adaptive_mcem import experiment
            starts = cfg["starts"] if args.task=="mcem" else [cfg["detailed_start"]]
            methods = {"mcem":("mcem","pxmcem"),"acceleration":("pxsquare",),
                       "ecme":("pxecme",)}[args.task]
            jobs = [pool.submit(experiment,r,s,cfg,method) for r in cfg["replicates"]
                    for s in starts for method in methods]
        for j in as_completed(jobs):
            print(j.result(),flush=True)


if __name__=="__main__":
    main()
