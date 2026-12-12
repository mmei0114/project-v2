"""Evaluate response-scale moments after fitting, with no selection by test labels."""
import numpy as np
from threadpoolctl import threadpool_limits

from dependence import score
from guarded_validation import Precision
from model import Data,Params,simulate
from run import ROOT,inputs,setup
from study import atomic_json,class_metrics
from validate_fixed_endpoint import BASE_CONFIG,STUDY,read


def equalized_variances(test,yt,beta,pi,A):
    W=test.z[0]@A
    variances=np.square(W).sum(-1)
    average=pi@variances
    floor=1e-12
    if np.min(variances)<=floor:
        return None
    L=W*np.sqrt(average/variances)[:,:,None]
    # Encode the visit loadings on an identity design without changing the fixed predictor.
    T=test.y.shape[1]
    indices=np.broadcast_to(np.eye(T),(test.n,T,T))
    x=np.concatenate((indices,test.x),axis=-1)
    dd=Data(x,test.y,test.mask,test.time,T,test.family)
    padded=np.concatenate((np.zeros((len(pi),T)),beta),axis=-1)
    model=Params(pi,padded,L)
    out=Precision(dd,read(BASE_CONFIG)).hermite(model,9)
    result=class_metrics(yt,out["tau"],np.arange(len(pi)))
    result.update(max_achieved_variance_difference=float(np.max(np.ptp(np.square(L).sum(-1),axis=0))))
    return result


def main():
    cfg,_,_=setup()
    ans={}
    for rep in cfg["replicates"]:
        row,opts,d,_,truth,_=inputs(rep,cfg)
        test,yt,_=simulate(row["test_seed"],**dict(opts,n=read(STUDY)["test_n"]))
        ans[rep]={}
        for arm in "ABCD":
            path=ROOT/f"rep-{rep:02d}"/f"{arm}.json"
            if path.exists():
                x=read(path)["assessment"]
                beta,pi,A=(np.array(x[q]) for q in ("beta","pi","A"))
                ans[rep][arm]=dict(score(d.x[0],d.z[0],truth,beta,np.array(x["D"])),
                                   variance_equalized=equalized_variances(test,yt,beta,pi,A))
    atomic_json(ROOT/"response-dependence.json",ans)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
