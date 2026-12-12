"""Independent, frozen-stream reproduction of the Poisson overflow."""
from pathlib import Path
import sys

import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"period3-final-extension"))
from common import read, write
from designs import paired
from adaptive_mcem import bank, fitted
from mcem import Kernel
from poisson_safety import delta, original_delta, UnrepresentableQ
from weighted import m_step

job=read(Path("results/period3-final-extension/tasks/sensitivity-poisson-0036/job.json"))
data,_,_=paired(job)
d=data["train"][0]
p=fitted(read(Path("results/period3-final-extension/tasks/sensitivity-poisson-0036/initial.json")))
kn=Kernel(d,p)
ss=np.random.SeedSequence(job["seeds"]["fit"])
u,w,_=bank(kn,ss,16,20,4)
raw,psi,m=m_step(d,p,[u]*4,w,120,True)
v,w,_=bank(kn,ss,16,40,4)
values=dict(residual=m["residual"])
for a in (0.01,0.1,1.):
    from model import Params
    x=Params((1-a)*p.pi+a*raw.pi,(1-a)*p.beta+a*raw.beta,(1-a)*p.A+a*raw.A)
    aux=(1-a)*np.eye(p.A.shape[-1])+a*psi
    try:
        revised=delta(d,v,w,p,x,aux)
    except UnrepresentableQ as e:
        values[str(a)]=dict(rejected=True,**e.diagnostics)
        continue
    with np.errstate(over="ignore",invalid="ignore"):
        archived=original_delta(d,v,w,p,x,aux)
    values[str(a)]=dict(rejected=False, old_nonfinite=int((~np.isfinite(archived)).sum()),
        max_abs_difference=float(abs(archived-revised).max()) if np.isfinite(archived).all() else None,
        min_gain=float(revised.min()),mean_gain=float(revised.mean()))
write(Path("results/period3-final-count-recovery/diagnostics/poisson-q-overflow.json"),values)
