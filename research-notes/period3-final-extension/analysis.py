"""Rebuild the primary analysis and diagnose the original uncertified cases."""
from pathlib import Path
import sys
from collections import Counter

import numpy as np

from common import HERE, MAIN, ROOT, load, read, source, task_path, write


def run(job):
    prior=HERE.parent/"period3-final-1000"
    sys.path.insert(0,str(prior))
    import summarize
    import figures
    records,terminal=summarize.gather(set(range(1,101)))
    if len(records)!=100 or terminal:
        raise ValueError("Frozen primary archive must include 100 complete cases.")
    target=task_path(job)
    full=summarize.aggregate(records,100)
    certified=[x for x in records if x["status"]["mle_certified"]]
    fail=[x for x in records if not x["status"]["mle_certified"]]
    agree=read(MAIN/"summaries/estimates-0100.json")
    np.testing.assert_allclose(full["classification"]["test"]["mle"]["ari"]["mean"],
                               agree["all"]["classification"]["test"]["mle"]["ari"]["mean"],atol=1e-12,rtol=0)
    cfg=read(Path("configs/guarded_validation.json"))["thresholds"]
    details=[]
    for x in fail:
        f=x["fit"]
        p=f["certificate"]
        failures=[key for key,passed in p["criteria"].items() if not passed]
        rep=x["meta"]["rep"]
        steps=[read_ for l in (source(rep)/"iterations.jsonl").read_text().splitlines()
               for read_ in [__import__("json").loads(l)] if read_.get("kind") in ("accepted","newton_accepted")]
        info=f["information"]
        details.append(dict(rep=rep,failures=failures,certificate=p,information=info,
                            endpoint=f["likelihood"],px=f["deterministic"],chains=f["chains"],
                            local_gap_limit=400*cfg["reference_gap_per_subject"],score_limit=cfg["legacy_score"],
                            test=x["assessment"]["test"]["mle"],covariance_error=x["recovery"]["full_relative"],
                            trajectory=steps,pi=f["aligned"]["pi"]))
    curve=np.array([x["recovery"]["subdiagonal"]["curves"] for x in records])
    full["lag_q05_q50_q95"]=np.quantile(curve,[.05,.50,.95],axis=0).tolist()
    groups=curve.reshape(100,2,2,10).mean(1)
    full["lag_by_covariance_group"]=dict(mean=groups.mean(0).tolist(),sd=groups.std(0,ddof=1).tolist(),
                                         q05_q50_q95=np.quantile(groups,[.05,.50,.95],axis=0).tolist())
    result=dict(all=full,certified_only=summarize.aggregate(certified,len(certified)),
                uncertified_only=summarize.aggregate(fail,len(fail)),failure_cases=details,
                certification=summarize.rate(len(certified),100),
                certificate_failures=dict(Counter(k for a in details for k in a["failures"])))
    folder=target/"figures"
    folder.mkdir(exist_ok=True)
    figures.ROOT=target
    (target/"truth").mkdir(exist_ok=True)
    write(target/"truth/design.json",read(MAIN/"truth/design.json"))
    figures.plot(records,result)
    write(target/"result.json",result)


if __name__=="__main__":
    run(read(sys.argv[1]))
