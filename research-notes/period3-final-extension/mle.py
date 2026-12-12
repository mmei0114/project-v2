"""Apply the frozen estimator and endpoint certificate to paired cases."""
from pathlib import Path
import sys

import numpy as np
from sklearn.metrics import adjusted_rand_score

from adaptive_mcem import fitted
from common import npz,read,source,task_path,write
from designs import FIT, ORACLE, PILOT, dense, easy, paired, prior, count_offset
from guarded_validation import Precision, CONFIG
from integrals import oracle, rqmc
from model import initialize, score, logkernel, curvature
from study import alignment, class_metrics
from validate_fixed_endpoint import fit, finish


def metrics(labels, posterior, ll, visits):
    if posterior.shape[1]==4:
        v=prior.score_with_recall(easy.metrics(labels,posterior,ll))
        v["classification_log_score"]=float(-np.log(posterior[np.arange(len(labels)),labels].clip(1e-300)).mean())
    else:
        hard=posterior.argmax(1)
        v=class_metrics(labels,posterior,None)
        v.update(log_per_subject=ll/len(labels), log_likelihood=ll,
                 fixed_partition_ari=float(adjusted_rand_score(labels//2,hard)),
                 covariance_partition_ari=float(adjusted_rand_score(labels%2,hard)),
                 component_composition=np.asarray(v["confusion_native"]).T.tolist())
    v["log_per_visit"]=ll/visits
    return v


def count_check(d, truth, folder):
    eta=(d.x @ truth.beta[0])[:8,:]
    eps=1e-4
    y=d.y[:8,:]
    g,h=score(d,eta,y),curvature(d,eta,y)
    g_num=(logkernel(d,eta+eps,y)-logkernel(d,eta-eps,y))/(2*eps)
    h_num=-(score(d,eta+eps,y)-score(d,eta-eps,y))/(2*eps)
    np.testing.assert_allclose(g,g_num,atol=1e-6,rtol=1e-6)
    np.testing.assert_allclose(h,h_num,atol=1e-6,rtol=1e-6)
    subset=d.take(slice(0,10))
    a=rqmc(subset,truth,8,31)
    b=dense.Rule(subset,truth,8,31).evaluate(truth)
    np.testing.assert_allclose(a["ll"],b["ll"],atol=1e-10,rtol=0)
    np.testing.assert_allclose(a["tau"],b["tau"],atol=1e-12,rtol=0)
    v=np.einsum("ti,kij,tj->kt",d.z[0],truth.D,d.z[0])
    conditional=d.x[0]@truth.beta.T
    marginal=np.exp(conditional.T+.5*v)
    write(folder/"count-validation.json",dict(offset=count_offset(),phi=d.size if d.family=="nb" else None,
          conditional_mean_at_zero=np.exp(conditional).mean(),marginal_mean=marginal.mean(),
          response_mean=float(y.mean()),zero_fraction=float(np.mean(d.y==0)),quantiles=np.quantile(d.y,[.5,.9,.99,.999,1]).tolist(),
          train_mean=float(d.y.mean()),max_gradient_difference=float(abs(g-g_num).max()),
          max_curvature_difference=float(abs(h-h_num).max()),no_count_truncation=True))


def run(job):
    folder=task_path(job)
    final=folder/"result.json"
    if final.is_file(): return
    if job["tag"] in ("poisson","nb") and job["needs"]:
        parent=folder.parent/job["needs"][0]
        audit=read(parent/"certificate.json")["certificate"]
        if not audit["criteria"]["independent_likelihood"]:
            write(folder/"preflight-block.json",dict(
                reason="The count-response preflight failed independent likelihood agreement at its MLE endpoint.",
                parent=job["needs"][0],failed=[k for k,v in audit["criteria"].items() if not v]))
            raise SystemExit(76)
    data,truth,target=paired(job)
    d,y,b=data["train"]
    test,yt,bt=data["test"]
    rep=job["rep"]
    tag=job["tag"]
    k=int(tag[1:]) if tag.startswith("K") else 4
    counts=d.family!="binary"
    if counts:
        count_check(d,truth,folder)
    arrays={}
    for split,(x,l,u) in data.items():
        for name,v in (("response",x.y),("mask",x.mask),("time",x.time),("labels",l),("b",u)):
            arrays[f"{split}_{name}"]=v
    npz(folder/"data.npz",**arrays)
    orig=read(source(rep)/"evaluation.json")
    seeds=job["seeds"]
    audit_config=read(CONFIG)
    policy=Precision(d,audit_config)
    prof=easy.Profiler(folder,PILOT["audit_profile_interval_seconds"])
    log=easy.log_function(folder,prof)
    checkpoint=folder/"checkpoint-fit.json"
    try:
        if checkpoint.exists():
            p=fitted(read(checkpoint)["p"])
            log(dict(kind="fit_resumed"))
        else:
            with prof.phase("initialization"):
                initial=initialize(d,k,4,seeds["init"],FIT["initialization"])
                write(folder/"initial.json",dense.as_dict(initial))
            with prof.phase("optimization"):
                p,transcript=fit(d,initial,policy,FIT,seeds["fit"],log)
                write(checkpoint,dict(p=dense.as_dict(p),transcript=transcript))
        transcript=read(checkpoint)["transcript"]
        bookmark=folder/"certificate.json"
        if not bookmark.is_file():
            with prof.phase("fixed_endpoint_audit"):
                audit=finish(p,policy,FIT,seeds["fit"],log,transcript["moves"])
                write(bookmark,audit)
        else:
            audit=read(bookmark)
        with prof.phase("assessment"):
            high=audit["likelihood"]["hermite"][-1]["order"]
            a=policy.hermite(p,high)
            ai=alignment(y,a["tau"])
            assessment={}
            pp={}
            for split,(dd,l,_) in data.items():
                v=a if split=="train" else policy.hermite(p,high,d=dd)
                tau=v["tau"] if ai is None else v["tau"][:,ai]
                assessment[split]=metrics(l,tau,v["ll"],dd.mask.sum())
                pp[f"{split}_mle"]=tau
            aligned=p if ai is None else p.take(ai)
            recovery=easy.assess_parameters(d,truth,target,aligned) if k==4 else {}
        oracle_rows={}
        success=True
        for split,(dd,l,_) in data.items():
            for name,par in (("full",truth),("pca",target)):
                key=f"{split}_{name}"
                reuse=k!=4 or job["module"]=="multistart" or (split=="test" and tag in ("n200","n800"))
                if reuse:
                    oracle_rows[key]=dict(source=rep,passed=orig["oracle_precision"][split][name],metrics=orig["assessment"][split][name])
                    continue
                saved=folder/f"{key}.json"
                if saved.is_file():
                    o=read(saved)
                else:
                    with prof.phase(key):
                        estimate,check=oracle(dd,par,seeds[split],ORACLE,dense.easy.prior.logger(folder/f"{key}.jsonl"),name)
                        o=dict(passed=check["passed"],audit=check,metrics=metrics(l,estimate["tau"],estimate["ll"],dd.mask.sum()))
                        npz(folder/f"{key}.npz",posterior=estimate["tau"])
                        write(saved,o)
                oracle_rows[key]=o
                success &= o["passed"]
        npz(folder/"posteriors.npz",**pp)
        profile=prof.close()
        write(final,dict(job=job,gate=bool(success),certified=audit["certificate"]["certified"],metrics=assessment,
            covariance=recovery,oracle=oracle_rows,profile=profile,truth=dense.as_dict(truth),target=dense.as_dict(target),
            aligned=dense.as_dict(aligned),initial=read(folder/"initial.json"),
            terminal=dict(px=transcript["starting"]["status"],newton=transcript["joint"]["status"]),
            scores=audit["certificate"],ll=audit["likelihood"]["hermite"][-1]["ll"],
            training_integration=[v["ll"] for v in audit["likelihood"]["hermite"]+audit["likelihood"]["rqmc"]],
            design_condition={s:dict(x=float(np.linalg.cond(x.x[x.mask])),z=float(np.linalg.cond(x.z[x.mask])))
                              for s,(x,_,_) in data.items()}))
    except BaseException:
        prof.close()
        raise


if __name__=="__main__":
    run(read(sys.argv[1]))
