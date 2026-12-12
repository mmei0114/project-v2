"""Truth-only PCA rank diagnostics with frozen quadrature tolerances."""
from dataclasses import replace
import sys
from time import perf_counter

import numpy as np

from common import CONF,npz,read,task_path,write
from designs import ORACLE,dense,easy,paired
from integrals import oracle
from mle import metrics
from model import loadings


def run(job):
    begin=perf_counter()
    folder=task_path(job)
    if (folder/"result.json").exists(): return
    data,t,_=paired(job)
    rank=int(job["tag"])
    model=replace(t,A=loadings(t.D,rank))
    config=read(CONF)
    rows={}
    for s,(dd,y,_) in data.items():
        wall=config["rank8_wall_budget_seconds"]/2 if rank==8 else None
        p,a=oracle(dd,model,job["seeds"][s],ORACLE,easy.prior.logger(folder/f"{s}.jsonl"),
                   "rank",powers=config["rank_powers"],wall=wall)
        rows[s]=dict(audit=a,metrics=metrics(y,p["tau"],p["ll"],dd.mask.sum()))
        npz(folder/f"{s}.npz",tau=p["tau"])
    q=t.D.shape[-1]
    cov_dim=q*rank-rank*(rank-1)//2
    write(folder/"result.json",dict(job=job,rank=rank,recovery=list(np.linalg.norm(model.D-t.D,axis=(1,2))/np.linalg.norm(t.D,axis=(1,2))),
          explained=(np.trace(model.D,axis1=1,axis2=2)/np.trace(t.D,axis1=1,axis2=2)).tolist(),
          eigenvalues=np.linalg.eigvalsh(t.D)[:,::-1].tolist(),covariance_parameters=cov_dim,
          all_parameters=3+4*(12+cov_dim),splits=rows,peak_rss=dense.peak_rss(),runtime=perf_counter()-begin))


if __name__=="__main__":
    run(read(sys.argv[1]))
