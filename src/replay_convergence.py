"""Reconstruct and independently audit equal-likelihood checkpoints from sweep logs."""
import argparse
import json

import numpy as np

from adaptive_mcem import bank
from convergence_experiment import OUT, data
from convergence_reference import Rule, aligned, as_dict, cov_change, m_step, reduce, residuals
from mcem import Kernel
from study import atomic_json


def replay(rep,method,iteration_limit=None):
    start = 0
    row,d,p,rec,archived = data(rep,start)
    path = OUT/f"{method}-{rep}-{start}.jsonl"
    if not path.exists():
        return None
    text = path.read_text()
    rows = [json.loads(x) for x in text[:text.rfind("\n")].splitlines()]
    accepted = {r["iteration"]:r for r in rows if r["kind"]=="accepted"}
    if not accepted:
        return None
    cfg = json.loads(open("configs/convergence.json").read())
    C = cfg["draws"]["chains"]
    seed = int(rec["sample_seed"]+13509)
    src = np.random.SeedSequence(seed)
    old = Rule(d,archived,0,0,hermite=7).evaluate(archived)["ll"]
    target = old+5.
    audit = []
    for r in rows:
        i = r["iteration"]
        if r["kind"]!="attempt" or i not in accepted:
            continue
        if iteration_limit is not None and i>iteration_limit:
            break
        kernel = Kernel(d,p)
        u,w,_ = bank(kernel,src,r["draws_per_chain"],r["burn"],C)
        src.spawn(C)  # The independent validation sampler used these child streams.
        if not r["route"]:
            continue
        est,psi,_ = m_step(d,p,[u]*len(p.pi),w,45,method=="pxmcem",
                           cfg["thresholds"]["m_step_score_per_visit"])
        new = aligned(p,reduce(est,psi))
        if not np.isclose(cov_change(p,new),accepted[i]["cov_change"],rtol=1e-6,atol=1e-8):
            raise RuntimeError(f"Cannot replay {rep}/{method}/{i}: covariance change differs.")
        p = new
        # Screen with a broad margin, then use the independent high-precision rule.
        if (iteration_limit is not None and i==iteration_limit) or accepted[i]["ll"]>=target-2:
            out = Rule(d,p,0,0,hermite=7).evaluate(p,derivative=True)
            audit.append(dict(iteration=i,log_ll=accepted[i]["ll"],gh7_ll=out["ll"],
                             time=accepted[i]["elapsed"],residual=residuals(d,p,out)))
            if (iteration_limit is None and out["ll"]>=target) or i==iteration_limit:
                break
    return dict(rep=rep,method=method,archive_ll=old,target=target,audit=audit,
                target_attained=bool(audit and audit[-1]["gh7_ll"]>=target),
                p=as_dict(p))


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("rep",type=int,choices=(0,1))
    cli.add_argument("method",choices=("mcem","pxmcem"))
    cli.add_argument("--iteration",type=int)
    args = cli.parse_args()
    value = replay(args.rep,args.method,args.iteration)
    if value is None:
        raise SystemExit("No accepted update is available.")
    name = OUT/f"replay-{args.rep}-{args.method}.json"
    atomic_json(name,value)
    print(name)
