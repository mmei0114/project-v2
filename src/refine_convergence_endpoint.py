"""Post hoc numerical reference in a basin reached by stochastic optimization."""
import argparse
import json
from time import perf_counter

from adaptive_mcem import fitted
from convergence_experiment import OUT, data, logger
from convergence_reference import Rule, as_dict, audit, moving_reference, residuals
from study import atomic_json


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--audit-existing",action="store_true")
    args = cli.parse_args()
    rep, s = 0, 0
    prefix = "mcem"
    original = json.loads((OUT/f"{prefix}-{rep}-{s}.json").read_text())
    p = fitted(original["p"])
    d = data(rep,s)[1]
    output = OUT/f"warm-ghref-{rep}-{s}.json"
    if args.audit_existing:
        result = json.loads(output.read_text())
        archived = fitted(result["p"])
        result["higher_order_audit"] = audit(d,archived,[13,13],246271)
        atomic_json(output,result)
        return
    start = perf_counter()
    gh0 = Rule(d,p,0,0,hermite=7).evaluate(p,derivative=True)
    out,trace = moving_reference(d,p,[(5,32),(7,12)],logger(output.with_suffix(".jsonl")))
    check = Rule(d,out,0,0,hermite=9).evaluate(out,derivative=True)
    audits = audit(d,out,[10,11,12],245991)
    atomic_json(output,dict(rep=rep,start=s,origin=prefix,
         input=dict(ll=gh0["ll"],**residuals(d,p,gh0)),
         audit=audits,gh=dict(ll=check["ll"],**residuals(d,out,check)),
         p=as_dict(out),trace=trace,time=perf_counter()-start))


if __name__=="__main__":
    main()
