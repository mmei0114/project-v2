"""Refine inconclusive accepted-step audits with the original tolerances."""
import json
import argparse
from pathlib import Path
import sys
from time import perf_counter

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"period3-final-extension"))
from adaptive_mcem import fitted
from common import read, write
from designs import paired
from integrals import hermite, rqmc

ARCH=Path("results/period3-final-extension")
OUT=Path("results/period3-final-count-recovery")


def run(family, limit=None):
    folder=OUT/"cases"/f"{family}-0036"
    d=paired(read(folder/"configuration.json")["job"])[0]["train"][0]
    job=read(folder/"configuration.json")["job"]
    previous=read(folder/"initial.json")
    document=[]
    for row in map(json.loads,(folder/"iterations.jsonl").read_text().splitlines()):
        if row["kind"] not in ("accepted","newton_accepted"):
            continue
        pa,pb=fitted(previous),fitted(row["p"])
        previous=row["p"]
        original=row["numerical_move"]
        if original["consistent"]:
            continue
        entries=[]
        for order in (9,11,13,15):
            t=perf_counter()
            gain=hermite(d,pb,order)["ll"]-hermite(d,pa,order)["ll"]
            entries.append(dict(order=order,gain=gain,seconds=perf_counter()-t))
            if len(entries)>=2 and abs(entries[-1]["gain"]-entries[-2]["gain"])<=.15:
                break
        match=abs(entries[-1]["gain"]-entries[-2]["gain"])<=.15
        independent=[]
        for j in (0,1):
            a=rqmc(d,pa,13,job["seeds"]["train"]+8763+len(document)*101+j)
            b=rqmc(d,pb,13,job["seeds"]["train"]+8763+len(document)*101+j)
            independent.append(dict(gain=b["ll"]-a["ll"],ess=float(min(a["ess"].min(),b["ess"].min()))))
        vals=[r["gain"] for r in independent]+[x["gain"] for x in entries[-2:]]
        qagree=max(x["gain"] for x in independent)-min(x["gain"] for x in independent)<=.15
        cross=max(abs(x["gain"]-entries[-1]["gain"]) for x in independent)
        resolved=match and qagree and cross<=max(.15,.15*abs(entries[-1]["gain"])) and min(vals)>0 and min(x["ess"] for x in independent)>=8
        document.append(dict(phase=row["phase"],iteration=row["iteration"],original=original,
                             hermite=entries,rqmc=independent,passed=resolved))
        write(OUT/"diagnostics"/f"{family}-accepted-move-precision.json",document)
        if limit and len(document)>=limit:
            break


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("family")
    cli.add_argument("--limit",type=int)
    args=cli.parse_args()
    run(args.family,args.limit)
