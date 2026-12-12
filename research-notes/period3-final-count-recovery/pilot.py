"""Count-only recovery runner. Source algorithms and original cases stay read-only."""
from pathlib import Path
import sys
import traceback
from functools import partial

import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"period3-final-extension"))
import adaptive_mcem
import endpoint_certificate
import validate_fixed_endpoint
from common import ROOT as OLD, read, write, npz
from designs import FIT, ORACLE, PILOT, paired, dense, easy
from guarded_validation import CONFIG, Precision
from validate_fixed_endpoint import fit, finish
from mle import metrics
from model import initialize
from study import alignment
from integrals import oracle
from weighted import m_step
from oracle_probe import evaluate, logcompare
from poisson_safety import adaptive_with_overflow_handling

OUT=Path("results/period3-final-count-recovery")


def gate(audit, oracles):
    return all(x["passed"] for x in oracles.values()) and audit["certificate"]["certified"]


def run(family,rep):
    job=next(j for j in read(OLD/"manifest/tasks.json")["jobs"] if j["tag"]==family and j["rep"]==rep)
    folder=OUT/"cases"/f"{family}-{rep:04d}"
    folder.mkdir(parents=True,exist_ok=True)
    if (folder/"status.json").exists():
        return
    config=read(OUT/"config/repair.json")
    write(folder/"configuration.json",dict(job=job, repair=config, fit=FIT, thresholds=read(CONFIG)))
    data,t,target=paired(job)
    d,y,_=data["train"]
    write(folder/"phase.json",{"phase":"paired-data ready"})
    npz(folder/"data.npz",**{f"{s}_{k}":v for s,(ds,labels,b) in data.items()
         for k,v in (("y",ds.y),("X",ds.x),("Z",ds.z),("time",ds.time),("mask",ds.mask),("labels",labels),("b",b))})
    prof=easy.Profiler(folder,PILOT["audit_profile_interval_seconds"])
    log=easy.log_function(folder,prof)
    try:
        optimizer=partial(count_m_step,limit=config["m_step_max_updates"])
        adaptive_mcem.m_step=endpoint_certificate.m_step=optimizer
        if family=="poisson":
            validate_fixed_endpoint.adaptive_fit=adaptive_with_overflow_handling(optimizer)
        audit_cfg=read(CONFIG)
        audit_cfg["audit"]["hermite_orders"]=config["endpoint_hermite"]
        audit_cfg["audit"]["rqmc_powers"]=config["endpoint_rqmc"]
        policy=Precision(d,audit_cfg)
        settings=FIT|config["optimization"]
        seeds=job["seeds"]
        ck=folder/"fit-checkpoint.json"
        with prof.phase("initialization"):
            initial=initialize(d,4,4,seeds["init"],FIT["initialization"])
            write(folder/"initial.json",dense.as_dict(initial))
        if not ck.exists():
            write(folder/"phase.json",{"phase":"Adaptive PX and joint Newton"})
            with prof.phase("optimization"):
                p,tr=fit(d,initial,policy,settings,seeds["fit"],log)
                write(ck,dict(p=dense.as_dict(p),transcript=tr))
        else:
            saved=read(ck)
            p,tr=adaptive_mcem.fitted(saved["p"]),saved["transcript"]
        mark=folder/"certificate.json"
        if not mark.exists():
            write(folder/"phase.json",{"phase":"Independent fixed endpoint certification"})
            with prof.phase("certificate"):
                a=finish(p,policy,settings,seeds["fit"],log,tr["moves"])
                write(mark,a)
        else:
            a=read(mark)
        h=a["likelihood"]["hermite"][-1]["order"]
        ra=policy.hermite(p,h)
        perm=alignment(y,ra["tau"])
        aligned=p.take(perm)
        recovery=easy.assess_parameters(d,t,target,aligned)
        assessment,oracles,posts={},{},{}
        write(folder/"phase.json",{"phase":"Prediction and independent Oracle"})
        for split,(ds,labels,_) in data.items():
            ev=ra if split=="train" else policy.hermite(p,h,d=ds)
            posts[split+"_mle"]=ev["tau"][:,perm]
            assessment[split]=metrics(labels,posts[split+"_mle"],ev["ll"],ds.mask.sum())
            for key,par in (("pca",target),("full",t)):
                name=split+"_"+key
                bookmark=folder/(name+".json")
                if bookmark.exists():
                    oracles[name]=read(bookmark)
                    continue
                with prof.phase(name):
                    log_oracle=easy.prior.logger(folder/(name+".jsonl"))
                    o,au=oracle(ds,par,seeds[split],ORACLE,log_oracle,key)
                    if family=="poisson" and key=="pca" and not au["passed"]:
                        resources=config["poisson_oracle"]
                        lower,chosen=[evaluate(ds,par,seeds[split],"GH",v) for v in resources["hermite_orders"]]
                        scrambles=[evaluate(ds,par,seeds[split]+delta,"RQMC",resources["power"]) for delta in resources["offsets"]]
                        checks=[logcompare(ds,chosen,v) for v in [lower,*scrambles]]+[logcompare(ds,*scrambles)]
                        o=chosen
                        au=dict(prior=au,passed=all(v["passed"] for v in checks),rescue=checks,levels=resources)
                    record=dict(passed=au["passed"], audit=au,metrics=metrics(labels,o["tau"],o["ll"],ds.mask.sum()))
                    npz(folder/(name+".npz"),posterior=o["tau"])
                    write(bookmark,record)
                    oracles[name]=record
        npz(folder/"predictions.npz",**posts)
        profile=prof.close()
        write(folder/"result.json",dict(job=job, metrics=assessment, covariance=recovery, oracles=oracles,
              profile=profile, aligned=dense.as_dict(aligned), certified=a["certificate"]["certified"],passed=gate(a,oracles)))
        write(folder/"status.json",dict(state="completed",passed=gate(a,oracles),certified=a["certificate"]["certified"]))
    except BaseException:
        prof.close()
        write(folder/"status.json",dict(state="error",passed=False,message=traceback.format_exc()))
        raise


def count_m_step(d,old,points,weights,steps,px=False,tol=2e-6,weighted_reducer=None,*,limit):
    return m_step(d,old,points,weights,max(steps,limit),px,tol,weighted_reducer)


if __name__=="__main__":
    run(sys.argv[1],int(sys.argv[2]))
