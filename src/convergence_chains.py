"""Paired burn-in and precision comparison on fixed archive/initial states."""
import numpy as np

from adaptive_mcem import bank, long_run_se
from convergence_experiment import OUT, data
from convergence_reference import Rule
from diagnostics import ess, rhat
from mcem import Kernel
from study import atomic_json


def run():
    C, M = 4, 512
    out = []
    for rep in (0,1):
        row, d, p0, _, archived = data(rep,0)
        for stage,p in (("initial",p0),("archive",archived)):
            prior = Rule(d,p,8,8728).evaluate(p)["tau"]
            uncertainty = -(prior*np.log(np.maximum(prior,1e-300))).sum(1)
            loc = np.argsort(uncertainty)[np.rint(np.array([.1,.5,.9])*(d.n-1)).astype(int)]
            sub = d.take(loc)
            oracle = Rule(sub,p,0,0,hermite=9)
            ref = oracle.evaluate(p,posterior=True)
            kernel = Kernel(sub,p)
            for burn in (10,40):
                u,w,accept = bank(kernel,np.random.SeedSequence(519+rep),M,burn,C)
                for i,k in enumerate(ref["tau"].argmax(1)):
                    ref_p = ref["tau"][i,k]
                    plus = sum((a[i]*g[i,:,0]).sum() for a,g in zip(ref["weights"],oracle.u))
                    stats = [("membership",w[k,i],ref_p),("score",u[i,:,0],plus)]
                    for name,values,target in stats:
                        for m in (32,128,512):
                            draws = values.reshape(C,M)[:,:m]
                            out.append(dict(rep=rep,stage=stage,subject=int(loc[i]),burn=burn,
                             draws_per_chain=m,stat=name,estimate=float(draws.mean()),
                             exact=float(target),rhat=rhat(draws),ess=ess(draws),
                             mcse=long_run_se(draws),acceptance=accept.tolist()))
    atomic_json(OUT/"burn-and-chain-precision.json",out)


if __name__=="__main__":
    run()
