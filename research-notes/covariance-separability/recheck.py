"""Independently revisit unresolved full-Oracle likelihood estimates at higher budgets."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
from scipy.special import expit
from threadpoolctl import threadpool_limits

from run import (LABELS, ROOT, check, config, evaluate, logger, primary_options,
                 rng_pair, scenario_parameters, score)
from model import simulate
from study import atomic_json
from joint_validation import read


def run(rep,scenario):
    cfg=config()
    folder=ROOT/f"rep-{rep:02d}"
    primary=read(folder/f"{scenario}.json")
    d,_,base=simulate(primary["seed"],**primary_options())
    p=scenario_parameters(base,cfg)[scenario]
    y,N,U=rng_pair(primary["seed"],base,d.n,d.y.shape[1],d.q)
    b=(p.A[y]@N[...,None])[...,0]
    eta=(d.x@p.beta[y,:,None]+d.z@b[...,None])[...,0]
    d.y=(U<expit(eta)).astype(float)
    with np.load(folder/f"{scenario}-posterior.npz") as z:
        assert np.array_equal(z["labels"],y) and np.array_equal(z["responses"],d.y)
        previous=dict(tau=z["full"],ll=primary["ll"]["full"])
    log=logger(folder/f"{scenario}-full-recheck.jsonl")
    # More Sobol points, with the original acceptance tolerances. Process one fit at a time.
    history=[]
    for power in (15,16):
        runs=[evaluate(d,p,primary["integration_seed"]+power*101+j,power=power) for j in (0,1)]
        combined=dict(tau=np.mean([r["tau"] for r in runs],axis=0),ll=float(np.mean([r["ll"] for r in runs])))
        audits=dict(independent=check(d,*runs,cfg),previous_budget=check(d,combined,previous,cfg))
        record=dict(power=power,runs=[r["log"] for r in runs],checks=audits)
        history.append(record)
        log(record)
        previous=combined
        if all(a["passed"] for a in audits.values()):
            break
    result=dict(rep=rep,scenario=scenario,passed=all(a["passed"] for a in audits.values()),
                chosen_power=power,history=history,full=score(y,combined["tau"]),ll=combined["ll"],
                original_full=primary["full"],original_ll=primary["ll"]["full"])
    atomic_json(folder/f"{scenario}-full-recheck.json",result)
    np.savez_compressed(folder/f"{scenario}-full-recheck.npz",full=combined["tau"])
    return rep,scenario,result["passed"],power


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--rep",type=int,action="append")
    args=cli.parse_args()
    reps=args.rep or list(range(1,len(config()["seeds"])+1))
    queue=[]
    for rep in reps:
        folder=ROOT/f"rep-{rep:02d}"
        for scenario in LABELS:
            record=read(folder/f"{scenario}.json")
            if not record["precision"]["full"]["passed"] and not (folder/f"{scenario}-full-recheck.json").exists():
                queue.append((rep,scenario))
    with threadpool_limits(limits=1),ProcessPoolExecutor(max_workers=1) as pool:
        for job in as_completed([pool.submit(run,*item) for item in queue]):
            print(*job.result(),flush=True)


if __name__=="__main__":
    main()
