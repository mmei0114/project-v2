"""Prespecified paired pilot for maximum likelihood under a shared loading plane."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits

from adaptive_mcem import fitted
from convergence_reference import as_dict, cov_change
from guarded_validation import Precision
from joint_information import louis
from joint_validation import high_values, logger, read
from model import Params, simulate
from shared_subspace import (SharedChart, dimensions, frame, full_loading_chart, information,
                             normalized, optimize, projected, reference, regular, rule)
from study import atomic_json, learned_metrics
from validate_fixed_endpoint import BASE_CONFIG, CONFIG, STUDY, ROOT as FROZEN_ROOT, digest, protocol

CONFIG_PATH = Path("configs/shared_subspace.json")
ROOT = Path("results/shared-subspace")


def read_config():
    cfg=read(CONFIG_PATH)
    protocol()
    if cfg["frozen_sha256"]!=digest(CONFIG):
        raise ValueError("The frozen base protocol changed.")
    return cfg


def inputs(rep):
    historical=read(FROZEN_ROOT/f"hybrid-{rep-1:02d}.json")
    options=read(STUDY)["defaults"].copy()
    del options["K"],options["r"]
    d,y,truth=simulate(historical["data_seed"],**options)
    test,yt,_=simulate(historical["test_seed"],**dict(options,n=read(STUDY)["test_n"]))
    return historical,(d,y,truth,test,yt)


def endpoint(d,p,s,policy,cfg,seed,log):
    chart=SharedChart(p,s)
    p=chart.decode(chart.initial)
    audits=policy.endpoint(p,seed+81)
    scales, matrices, rows = [],[],[]
    for h in cfg["certificate_orders"]:
        ll,g,C,I=information(d,chart,policy,h)
        b,H,scale=normalized(g,C,I)
        eig=np.linalg.eigvalsh(H)
        scales.append(scale)
        matrices.append(H)
        direction=np.linalg.solve(I,g) if eig[0]>0 else None
        gain=float(g@direction/2) if direction is not None else None
        cov=cov_change(p,chart.decode(chart.initial+direction)) if direction is not None else None
        rows.append(dict(order=h,ll=ll,score=float(abs(b).max()),eigen_min=float(eig[0]),
                         quadratic_gain=gain,newton_covariance_change=cov))
        log(dict(kind="certificate_curvature",**rows[-1]))
    ratio=scales[0]/scales[1]
    error=float(np.linalg.norm(matrices[0]*ratio[:,None]*ratio[None,:]-matrices[1],2))
    lower=rows[-1]["eigen_min"]-2*error
    ref,ref_time=reference(d,p,s,policy,cfg,log)
    ref_audit=policy.endpoint(ref,seed+2821)
    # Preserve both absolute estimates. The conservative gap compares the worst compatible values.
    gap=max(x["ll"] for x in high_values(ref_audit))-min(x["ll"] for x in high_values(audits))
    lim=policy.cfg["audit"]["hermite_agreement"]
    V,B=chart.factors(chart.initial)
    geometry=regular(p,s,cfg)
    ortho=float(np.linalg.norm(V.T@V-np.eye(s)))
    checks=dict(integrals=bool(audits["trusted"] and ref_audit["trusted"] and abs(rows[-1]["ll"]-audits["hermite"][-1]["ll"])<=lim),
                regular_interior=bool(geometry["feasible"] and ortho<=cfg["orthogonality_max"]),
                stationarity=all(x["score"]<cfg["scaled_score_max"] for x in rows),
                positive_identifiable_information=bool(lower>0),
                local_step=all(x["quadratic_gain"] is not None and
                               x["quadratic_gain"]<cfg["local_quadratic_gain_max_nats"] and
                               x["newton_covariance_change"]<cfg["local_covariance_change_max"] for x in rows),
                reference_gap=bool(gap<=d.n*cfg["reference_gap_per_subject"]))
    out=dict(certified=all(checks.values()),checks=checks, endpoint=audits, curvature=rows,
             information_error=error,information_lower=lower,ref=ref_audit,ref_time=ref_time,
             ref_p=as_dict(ref),gap=gap,orthogonality=ortho,geometry=geometry)
    log(dict(kind="certificate",**out))
    return p,V,B,out


def assess(data,p,policy,order,seed,s):
    d,y,truth,test,yt=data
    m=learned_metrics(d,y,truth,test,yt,p,seed,evaluate=lambda dd,pa,_:policy.hermite(pa,order,d=dd))
    aligned=p.take(m["label_permutation"])
    r=p.A.shape[-1]
    true=np.linalg.eigvalsh(truth.D)[:,-r:][:,::-1]
    est=np.linalg.eigvalsh(aligned.D)[:,-r:][:,::-1]
    pairs=[(k,j) for k in range(len(p.pi)) for j in range(k) if k%2!=j%2]
    contrasts=lambda D: [float(np.linalg.norm(D[k]-D[j])) for k,j in pairs]
    m.update(bic=float(-2*m["train_ll"]+dimensions(s,d.q,r,len(p.pi),d.x.shape[-1])*np.log(d.n)),
             eigenvalues=est.tolist(),eigenvalues_true=true.tolist(),
             eigenvalue_rmse=float(np.sqrt(np.mean((est-true)**2))),between_covariance=contrasts(aligned.D),
             between_covariance_true=contrasts(truth.D),
             covariance_group_centroid_error=float(np.linalg.norm(
                 (aligned.D[[0,2]].mean(0)-aligned.D[[1,3]].mean(0))-
                 (truth.D[0]-truth.D[1]))/np.linalg.norm(truth.D[0]-truth.D[1])))
    return m


def check_correctness(rep,cfg):
    started=perf_counter()
    hist,(d,*_)=inputs(rep)
    p=fitted(hist["p"])
    # Use all primary-design subjects. Fixed low-order nodes give exact derivative targets.
    policy=Precision(d,read(BASE_CONFIG))
    rng=np.random.default_rng(86421)
    checks={}
    for s in cfg["dimensions"]:
        ch=SharedChart(projected(p,s),s)
        x=ch.initial + rng.normal(scale=.002,size=len(ch.initial))
        p_test=ch.decode(x)
        V,B=ch.factors(x)
        fixed=rule(d,p_test,policy,3)
        ll,g,C,M=louis(d,p_test,full_loading_chart(p_test),fixed)
        J=ch.jacobian(x)
        g1=J.T@g
        I=J.T@(C-M)@J-ch.second_term(g)
        error=[]
        for j in range(4):
            v=rng.normal(size=len(x))
            if j==1 and s<d.q:
                v[:ch.base]=0
            v/=np.linalg.norm(v)
            h=1e-5
            outs=[fixed.evaluate(ch.decode(w),True) for w in (x+h*v,x-h*v)]
            dg=(ch.grad(x+h*v,outs[0])-ch.grad(x-h*v,outs[1]))/(2*h)
            error.append(dict(score=float(abs((outs[0]["ll"]-outs[1]["ll"])/(2*h)-g1@v)),
                              hessian=float(np.max(abs(dg+I@v)))))
        R=np.linalg.qr(rng.normal(size=(s,s)))[0]
        Br=np.linalg.qr(rng.normal(size=(len(p.pi),p.A.shape[-1],p.A.shape[-1])))[0]
        cov_error=float(abs((V@R@(R.T@B)).copy()-p_test.A).max())
        rotate=float(np.max(abs((p_test.A@Br)@(p_test.A@Br).swapaxes(-2,-1)-p_test.D)))
        ortho=float(np.linalg.norm(V.T@V-np.eye(s)))
        equivalence=float(np.max(abs(ch.decode(ch.initial).D-p.D))) if s==d.q else None
        ll_equivalence=abs(policy.hermite(ch.decode(ch.initial),9)["ll"]-policy.hermite(p,9)["ll"]) if s==d.q else None
        sv=np.linalg.svd(J,compute_uv=False)
        target=dimensions(s,d.q,p.A.shape[-1],len(p.pi),p.beta.shape[1])
        rank=[int(np.linalg.matrix_rank(D)) for D in p_test.D]
        passed=(len(x)==target and sv[-1]>1e-6 and ortho<1e-12 and cov_error<1e-12 and rotate<1e-12 and
                max(rank)<=p.A.shape[-1] and max(y["score"] for y in error)<5e-6 and
                max(y["hessian"] for y in error)<5e-6 and (equivalence is None or
                                                          (equivalence<1e-12 and ll_equivalence<.15)))
        checks[s]=dict(pass_=bool(passed),errors=error,dimension=target,jacobian_min_sv=float(sv[-1]),
                       loading_error=cov_error,rotation_covariance_error=rotate,orthogonality=ortho,
                       s10_covariance_error=equivalence,s10_GH9_difference=ll_equivalence,rank=rank)
    lower_span=regular(projected(p,4),6,cfg)
    rank_deficient=p.A.copy()
    rank_deficient[0,:,-1]=0.
    class_rank_loss=regular(Params(p.pi,p.beta,rank_deficient),d.q,cfg)
    tiny_weight=Params(np.r_[1e-5,p.pi[1:]*(1-1e-5)/p.pi[1:].sum()],p.beta,p.A)
    boundary_weight=regular(tiny_weight,d.q,cfg)
    degeneracy=dict(lower_joint_span=lower_span,individual_rank_loss=class_rank_loss,small_weight=boundary_weight)
    result=dict(rep=rep,checks=checks,degeneracy=degeneracy,
                passed=all(x["pass_"] for x in checks.values()) and not any(x["feasible"] for x in degeneracy.values()),
                seconds=perf_counter()-started)
    atomic_json(ROOT/"correctness.json",result)
    if not result["passed"]:
        raise ArithmeticError(result)
    print(f"Correctness checks passed on dataset {rep}.",flush=True)


def run(rep):
    cfg=read_config()
    folder=ROOT/f"rep-{rep:02d}"
    folder.mkdir(parents=True,exist_ok=True)
    historical,data=inputs(rep)
    d,*_=data
    origin=fitted(historical["p"])
    seed=int(historical["seed"])+74919
    previous=None
    models=[]
    for s in cfg["dimensions"]:
        path=folder/f"s{s}.json"
        if path.exists():
            item=read(path)
            if item["protocol_sha256"]!=digest(CONFIG_PATH):
                raise ValueError(f"Protocol changed for {path}")
            previous=fitted(item["p"])
            models.append(item)
            continue
        log_path=path.with_suffix(".jsonl")
        write=logger(log_path)
        started=perf_counter()
        policy=Precision(d,read(BASE_CONFIG))
        p=projected(origin,s)
        sources=[]
        if previous is not None:
            # Embed the smaller model and add a vanishing, training-derived full-span perturbation.
            # A positive-rank perturbation is required because the exact embedding is a singular stratum.
            V,_=frame(previous.A,s)
            augmented=Params(previous.pi,previous.beta,previous.A+1e-3*(V@(V.T@origin.A)))
            if regular(augmented,s,cfg)["feasible"]:
                sources.append(("nested perturbation",augmented))
        sources.append(("pooled independent",p))
        initials={name:policy.hermite(a,9)["ll"] for name,a in sources}
        winner=max(sources,key=lambda a:initials[a[0]])
        # Prefer the regular pooled start unless the embedded basin already improves it.
        def log(row,estimate=None,V=None,B=None):
            write(dict(rep=rep,s=s,**row))
            if estimate is not None:
                atomic_json(folder/f"checkpoint-s{s}.json",dict(p=as_dict(estimate),V=V.tolist(),B=B.tolist(),last=row))
        log(dict(kind="start",initial_likelihoods=initials,source=winner[0]))
        p,trace=optimize(d,winner[1],s,policy,cfg,seed+s,log)
        p,V,B,cert=endpoint(d,p,s,policy,cfg,seed+100*s,log)
        fit_elapsed=perf_counter()-started
        order=cert["endpoint"]["hermite"][-1]["order"]
        metrics=assess(data,p,policy,order,seed,s)
        item=dict(rep=rep,s=s,dimensions=dimensions(s,10,4,4,12),protocol_sha256=digest(CONFIG_PATH),
                  data_seed=historical["data_seed"],test_seed=historical["test_seed"],seed=seed,
                  p=as_dict(p),V=V.tolist(),B=B.tolist(),initial_likelihoods=initials,start=winner[0],
                  trace=trace,certificate=cert,metrics=metrics,fit_and_audit_seconds=fit_elapsed,
                  wall_seconds=perf_counter()-started)
        atomic_json(path,item)
        previous=p
        models.append(item)
        print(f"Dataset {rep}, s={s}: {trace['status']}, certified={cert['certified']}",flush=True)
    ls=[e["metrics"]["train_ll"] for e in models]
    bics={e["s"]:e["metrics"]["bic"] for e in models}
    pass_bics={e["s"]:bics[e["s"]] for e in models if e["certificate"]["certified"]}
    atomic_json(folder/"selection.json",dict(rep=rep,likelihoods=ls,
                adjacent_differences=np.diff(ls).tolist(),nested=bool(min(np.diff(ls))>=-cfg["nested_slack_nats"]),
                bic=bics,raw_bic_s=min(bics,key=bics.get),certified_bic_s=min(pass_bics,key=pass_bics.get) if pass_bics else None,
                formal_archive=dict(metrics=historical["recovery"], certified=historical["certificate"]["certified"],
                                    seconds=historical["seconds"])))


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode",choices=("verify","first","rest"))
    ap.add_argument("--jobs",type=int,default=2)
    args=ap.parse_args()
    cfg=read_config()
    ROOT.mkdir(parents=True,exist_ok=True)
    rep=cfg["correctness_dataset_one_based"]
    with threadpool_limits(limits=1):
        if args.mode=="verify":
            check_correctness(rep,cfg)
        elif args.mode=="first":
            if not read(ROOT/"correctness.json")["passed"]:
                raise SystemExit("Derivative and geometry verification failed.")
            run(rep)
        else:
            first=read(ROOT/f"rep-{rep:02d}"/"selection.json")
            if not first["nested"]:
                raise SystemExit("First case has unresolved nesting violations.")
            with ProcessPoolExecutor(max_workers=args.jobs) as pool:
                for f in as_completed([pool.submit(run,j) for j in cfg["replicates_one_based"] if j!=rep]):
                    f.result()
