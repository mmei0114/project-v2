"""Independently re-anchor integration at the completed stochastic endpoints."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json

from adaptive_mcem import fitted
from convergence_experiment import OUT, data
from convergence_reference import Rule, residuals
from study import atomic_json


def audit(path):
    target = path.with_name("endpoint-"+path.name)
    if target.exists():
        return str(target)
    row = json.loads(path.read_text())
    if row.get("deferred"):
        return None
    d = data(row["rep"],row["start"])[1]
    p = fitted(row["p"])
    v = Rule(d,p,0,0,hermite=7).evaluate(p,derivative=True)
    result = dict(order=7,ll=v["ll"],**residuals(d,p,v))
    discrepancy = v["ll"]-row["terminal"][-1]["ll"]
    if abs(discrepancy)>.5 or row["locally_certified"]:
        q9 = Rule(d,p,0,0,hermite=9).evaluate(p,derivative=True)
        result["order9"] = dict(ll=q9["ll"],**residuals(d,p,q9))
    result["rqmc_trace_last"] = row["trajectory"][-1]["ll"] if row["trajectory"] else None
    result["qmc"] = [a["ll"] for a in row["terminal"]]
    atomic_json(target,result)
    return str(target)


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--jobs",type=int,default=2)
    args = cli.parse_args()
    files = [x for stem in ("mcem","pxmcem","pxsquare","pxecme")
             for x in sorted(OUT.glob(stem+"-*.json"))]
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        tasks = [pool.submit(audit,f) for f in files]
        for job in as_completed(tasks):
            path = job.result()
            if path:
                print(path,flush=True)
