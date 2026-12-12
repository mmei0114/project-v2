"""Fit and score the prespecified oracle interventions on five archived datasets."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits

from adaptive_mcem import fitted
from convergence_reference import as_dict
from guarded_validation import Precision
from joint_validation import CONFIG as NEWTON_CONFIG, logger, read
from model import Params, loadings, simulate
from oracle_attribution import (FreeBlocks, RestrictedChart, certify, information, optimize, rule_at)
from study import alignment, atomic_json, class_metrics, recovery
from validate_fixed_endpoint import BASE_CONFIG, CONFIG, ROOT as ARCHIVE, STUDY, digest, protocol

ROOT = Path("results/oracle-attribution")
SPEC = Path("configs/oracle_attribution.json")
BLOCKS = {"B": FreeBlocks(beta=False), "C": FreeBlocks(covariance=False),
          "F": FreeBlocks(pi=False), "D": FreeBlocks(), "basin": FreeBlocks()}


def config():
    cfg = read(SPEC)
    protocol()
    if digest(CONFIG) != cfg["frozen_sha256"]:
        raise ValueError("The frozen base protocol differs from the diagnostic specification.")
    cfg.update(newton=read(NEWTON_CONFIG)["newton"], lambda_min_mix=.002)
    return cfg


def inputs(rep,cfg):
    archive=read(ARCHIVE/f"hybrid-{rep-1:02d}.json")
    opts=read(STUDY)["defaults"].copy()
    k,r=opts.pop("K"),opts.pop("r")
    train,y,truth=simulate(archive["data_seed"],**opts)
    test,yt,_=simulate(archive["test_seed"],**dict(opts,n=read(STUDY)["test_n"]))
    got=dict(n=train.n,T=train.y.shape[1],K=k,p=train.x.shape[-1],q=train.q,r=r)
    if got != cfg["dimensions"]:
        raise ValueError(f"Unexpected archived dimensions: {got}.")
    oracle=Params(truth.pi,truth.beta,loadings(truth.D,r))
    policy=Precision(train,read(BASE_CONFIG))
    p=fitted(archive["p"])
    perm=alignment(y,policy.hermite(p,9)["tau"])
    if list(perm)!=archive["recovery"]["label_permutation"]:
        raise ValueError("Archived alignment disagrees with the common GH9 assessment.")
    return archive,(train,y,test,yt),truth,oracle,p.take(perm),policy,perm


def replace(p,e,arm):
    return Params(e.pi if arm=="F" else p.pi,e.beta if arm=="B" else p.beta,
                  e.A if arm=="C" else p.A)


def assess(data,p,truth,policy):
    d,y,test,yt=data
    train=policy.hermite(p,9)
    held_out=policy.hermite(p,9,d=test)
    ids=np.arange(len(p.pi))
    cov=recovery(d,truth,p)
    projected={}
    for key in ("rel_D","target_dist","subspace"):
        results=[row[key] for row in cov if row[key] is not None]
        projected[key]=float(np.mean(results)) if results else None
    alternative=alignment(y,train["tau"])
    return dict(train=class_metrics(y,train["tau"],ids),test=class_metrics(yt,held_out["tau"],ids),
                train_ll=train["ll"],test_ll=held_out["ll"],test_logscore=held_out["ll"]/test.n,
                beta_rmse=float(np.sqrt(np.mean(np.square(p.beta-truth.beta)))),
                pi_rmse=float(np.sqrt(np.mean(np.square(p.pi-truth.pi)))), **projected,
                covariance_by_class=cov,
                posterior_entropy=float(np.mean(-np.sum(train["tau"]*np.log(np.maximum(train["tau"],1e-300)),axis=1))),
                realignment_sensitivity=dict(permutation=alternative.tolist(),
                                             test=class_metrics(yt,held_out["tau"],alternative)))


def log_at(folder,name):
    write=logger(folder/f"{name}.jsonl")
    checkpoint=folder/f"checkpoint-{name}.json"
    def log(row,p=None):
        if p is not None:
            row=dict(row,p=as_dict(p))
        write(row)
        if p is not None and row["kind"] in ("accepted","certificate"):
            atomic_json(checkpoint,row)
    return log


def fit_arm(d,p,free,pol,cfg,seed,log):
    log(dict(kind="initial",free=vars(free),ll=pol.hermite(p,9)["ll"]),p)
    estimate,trace=optimize(d,p,free,pol,cfg,seed,log)
    estimate,audit=certify(d,estimate,free,pol,cfg,seed+11071,log)
    return estimate,trace,audit


def supervised(data,p,cfg,seed,folder):
    d,y,_,_=data
    clock=perf_counter()
    probabilities=np.bincount(y,minlength=len(p.pi))/d.n
    fits,bs,As=[],[],[]
    for k in range(len(p.pi)):
        part=d.take(y==k)
        single=Params(np.ones(1),p.beta[k:k+1],p.A[k:k+1])
        log=log_at(folder,f"D-class{k+1}")
        estimate,trace,audit=fit_arm(part,single,FreeBlocks(pi=False),Precision(part,read(BASE_CONFIG)),
                                     cfg,seed+1403*k,log)
        fits.append(dict(class_id=k+1,n=part.n,trace=trace,certificate=audit,
                         conditional_ll=audit["endpoint"]["hermite"][-1]["ll"]))
        bs.append(estimate.beta[0])
        As.append(estimate.A[0])
    p_out=Params(probabilities,np.array(bs),np.array(As))
    interior=bool(np.min(probabilities)>cfg["lambda_min_mix"])
    c=dict(certified=all(x["certificate"]["certified"] for x in fits) and interior,
           classes=fits,weight_check=interior,
           gap=sum(x["certificate"]["gap"] for x in fits),
           conditional_ll=float(np.bincount(y)@np.log(probabilities)+sum(x["conditional_ll"] for x in fits)))
    trace=dict(status="; ".join(x["trace"]["status"] for x in fits),seconds=sum(x["trace"]["seconds"] for x in fits))
    return p_out,trace,c,perf_counter()-clock


def verify(cfg):
    _,(d,y,_,_),_,oracle,p,_,_=inputs(1,cfg)
    rng=np.random.default_rng(54321)
    results={}
    for arm in ("B","C","F","D"):
        dd=d if arm!="D" else d.take(y==0)
        start=replace(p,oracle,arm) if arm!="D" else Params(np.ones(1),p.beta[:1],p.A[:1])
        free=BLOCKS[arm] if arm!="D" else FreeBlocks(pi=False)
        chart=RestrictedChart(start,free)
        x=chart.initial
        origin=chart.decode(x)
        policy=Precision(dd,read(BASE_CONFIG))
        rule=rule_at(dd,origin,policy,3)
        _,g,complete,missing=information(dd,chart,rule)
        expected={"B":139,"C":51,"F":184,"D":46}[arm]
        tests=[]
        for _ in range(3):
            v=rng.normal(size=len(x))
            v/=np.linalg.norm(v)
            h=1e-5
            a,b=(chart.decode(x+t*h*v) for t in (1,-1))
            ev_a,ev_b=(rule.evaluate(z,True) for z in (a,b))
            ds=(chart.score(ev_a)-chart.score(ev_b))/(2*h)
            fixed={k:float(np.max(abs(getattr(a,k)-getattr(b,k)))) for k in ("beta","D","pi")
                   if ((k=="beta" and not free.beta) or (k=="D" and not free.covariance) or (k=="pi" and not free.pi))}
            tests.append(dict(score=float(abs((ev_a["ll"]-ev_b["ll"])/(2*h)-g@v)),
                              hessian=float(np.max(abs(ds+(complete-missing)@v))),fixed=fixed))
        results[arm]=dict(dimension=len(x),passed=len(x)==expected and all(
            row["score"]<5e-6 and row["hessian"]<5e-6 and max(row["fixed"].values(),default=0.)<1e-12 for row in tests),tests=tests)
    atomic_json(ROOT/"correctness.json",results)
    if not all(z["passed"] for z in results.values()):
        raise ArithmeticError(results)
    print("Projected score, information and fixed-block checks passed.",flush=True)


def run(rep):
    cfg=config()
    archive,data,truth,oracle,p,policy,perm=inputs(rep,cfg)
    d,_,_,_=data
    folder=ROOT/f"rep-{rep:02d}"
    folder.mkdir(parents=True,exist_ok=True)
    historic=read(Path(f"results/runs/main-{rep-1:02d}-mcem.json"))
    if historic["seeds"]["data"]!=archive["data_seed"] or historic["seeds"]["test"]!=archive["test_seed"]:
        raise ValueError("The oracle archive uses different data.")
    meta=dict(rep=rep,spec_sha256=digest(SPEC),data_seed=archive["data_seed"],test_seed=archive["test_seed"],
              archived_alignment=perm.tolist(),historical_pca_oracle_train=historic["oracle_rank"])
    base_seed=int(archive["seed"])+90231
    result={}
    for idx,arm in enumerate(("A","E","plug_beta","plug_covariance","plug_pi","B","C","F","D","basin")):
        path=folder/f"{arm}.json"
        if path.exists():
            result[arm]=read(path)
            if result[arm]["spec_sha256"]!=digest(SPEC):
                raise ValueError(f"Protocol changed for {path}.")
            continue
        begin=perf_counter()
        trace,cert,historical_wall=None,None,None
        constraint_error=None
        seed=base_seed+9017*idx
        if arm=="A":
            estimate=p
            cert=archive["certificate"]
            historical_wall=archive["seconds"]
            trace=dict(status=archive["run"]["joint"]["status"],seconds=archive["run"]["optimization_seconds"])
        elif arm=="E":
            estimate=oracle
        elif arm.startswith("plug_"):
            estimate=replace(p,oracle,dict(plug_beta="B",plug_covariance="C",plug_pi="F")[arm])
        elif arm=="D":
            estimate,trace,cert,_=supervised(data,p,cfg,seed,folder)
        else:
            initial=fitted(result["D"]["p"]) if arm=="basin" else replace(p,oracle,arm)
            estimate,trace,cert=fit_arm(d,initial,BLOCKS[arm],policy,cfg,seed,log_at(folder,arm))
            blocks=dict(B="beta",C="D",F="pi")
            if arm in blocks:
                key=blocks[arm]
                constraint_error=float(np.max(abs(getattr(estimate,key)-getattr(oracle,key))))
                if constraint_error>1e-12:
                    raise ArithmeticError(f"{arm} changed fixed {key} by {constraint_error}.")
        metrics=assess(data,estimate,truth,policy)
        if arm=="A" and (abs(metrics["train_ll"]-archive["recovery"]["train_ll"])>.15 or
                         abs(metrics["test"]["ari"]-archive["recovery"]["test"]["ari"])>1e-12):
            raise ValueError("Failed to reproduce the archived A assessment.")
        item=dict(meta,arm=arm,p=as_dict(estimate),trace=trace,certificate=cert,metrics=metrics,
                  source_wall_seconds=historical_wall,wall_seconds=perf_counter()-begin,fixed_block_error=constraint_error)
        atomic_json(path,item)
        result[arm]=item
        print(f"dataset {rep} arm {arm}: {cert['certified'] if cert is not None else 'scored'}, {item['wall_seconds']:.1f}s",flush=True)
    return rep


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("verify","run"))
    parser.add_argument("--jobs",type=int,default=3)
    parser.add_argument("--rep",type=int,action="append")
    a=parser.parse_args()
    cfg=config()
    ROOT.mkdir(parents=True,exist_ok=True)
    with threadpool_limits(limits=1):
        if a.mode=="verify":
            verify(cfg)
        else:
            if not all(x["passed"] for x in read(ROOT/"correctness.json").values()):
                raise SystemExit("Constrained derivative verification failed.")
            reps=a.rep or cfg["replicates_one_based"]
            if any(rep not in cfg["replicates_one_based"] for rep in reps):
                raise SystemExit("Dataset outside the prespecified pilot.")
            if len(set(reps))!=len(reps):
                raise SystemExit("Duplicate dataset.")
            with ProcessPoolExecutor(max_workers=a.jobs) as pool:
                for f in as_completed([pool.submit(run,r) for r in reps]):
                    print(f"Dataset {f.result()} completed.",flush=True)
