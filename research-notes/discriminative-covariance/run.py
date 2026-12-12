"""Paired pilot using one prospectively specified training-only start per method."""
import argparse
from concurrent.futures import ProcessPoolExecutor,as_completed
from pathlib import Path
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits

from adaptive_mcem import fitted
from convergence_reference import as_dict
from covariance import CommonChart,contrast_matrices,geometry,starts
from guarded_validation import Precision
from joint_validation import CONFIG as JOINT_CONFIG,logger,read
from model import initialize,loadings,simulate,Params
from oracle_attribution import rule_at
from study import atomic_json,learned_metrics,class_metrics
from validate_fixed_endpoint import BASE_CONFIG,CONFIG,STUDY,ROOT as PRIMARY,digest,protocol,fit,finish
import structured

DIR=Path(__file__).resolve().parent
SPEC=DIR/"config.json"
ROOT=Path("results/discriminative-covariance")


def setup():
    cfg=read(SPEC)
    core=protocol()
    if digest(CONFIG)!=cfg["frozen_protocol_sha256"]:
        raise ValueError("Frozen production protocol changed.")
    cfg.update(seconds=core["optimization_seconds"],updates=core["newton_updates"])
    return cfg,core,read(JOINT_CONFIG)["newton"]


def inputs(rep,cfg):
    row=read(PRIMARY/f"hybrid-{rep-1:02d}.json")
    opts=read(STUDY)["defaults"].copy()
    K,r=opts.pop("K"),opts.pop("r")
    data,y,truth=simulate(row["data_seed"],**opts)
    expected=cfg["dimensions"]
    if dict(n=data.n,T=data.y.shape[1],K=K,p=data.x.shape[-1],q=data.q,r=r)!={k:v for k,v in expected.items() if k!="r0"}:
        raise ValueError("Unexpected primary design.")
    p=initialize(data,K,r,row["init_seed"],0)
    return row,opts,data,y,truth,p


def log_at(folder,arm):
    write=logger(folder/f"{arm}.jsonl")
    def log(row,p=None):
        if p is not None:
            row=dict(row,p=as_dict(p))
        write(row)
        if p is not None and row.get("kind") in ("accepted","certificate","fit_endpoint"):
            atomic_json(folder/f"checkpoint-{arm}.json",row)
    return log


def norm(a):
    return float(np.linalg.norm(a))


def assess(d,y,truth,test,yt,p,policy,seed):
    result=learned_metrics(d,y,truth,test,yt,p,seed,evaluate=lambda dd,p,_:policy.hermite(p,9,d=dd))
    p=p.take(result["label_permutation"])
    target=loadings(truth.D,p.A.shape[-1]); target=target@target.swapaxes(-1,-2)
    errors=[]
    for k in range(len(p.pi)):
        for j in range(k):
            actual=truth.D[k]-truth.D[j]
            fit_delta=p.D[k]-p.D[j]
            diff=fit_delta-actual
            magnitude=norm(actual)
            Z=d.z[0]
            longitudinal=Z@actual@Z.T
            off=~np.eye(len(Z),dtype=bool)
            longitudinal_error=(Z@diff@Z.T)[off]
            entry=dict(k=k+1,h=j+1,truth_size=magnitude,fitted_size=norm(fit_delta),absolute_error=norm(diff),
                       relative_error=norm(diff)/magnitude if magnitude>1e-12 else None,
                       target_error=norm(fit_delta-(target[k]-target[j])),
                       diagonal_error=norm(np.diag(diff)),off_diagonal_error=norm(diff-np.diag(np.diag(diff))),
                       visit_variance_error=norm(np.diag(Z@diff@Z.T)),
                       longitudinal_offdiag_error=norm(longitudinal_error),
                       longitudinal_offdiag_relative=norm(longitudinal_error)/norm(longitudinal[off]) if magnitude>1e-12 else None,
                       estimate=fit_delta.tolist(),truth=actual.tolist())
            errors.append(entry)
    result.update(delta_by_pair=errors,
                  delta_relative=float(np.mean([x["relative_error"] for x in errors if x["relative_error"] is not None])),
                  delta_null_abs=float(np.mean([x["fitted_size"] for x in errors if x["truth_size"]<1e-12])),
                  longitudinal_delta_offdiag=float(np.mean([x["longitudinal_offdiag_relative"] for x in errors if x["relative_error"] is not None])),
                  visit_variance_pair_error=float(np.mean([x["visit_variance_error"] for x in errors])))
    bt=p.beta
    same=[(0,1),(2,3)]
    result["spurious_beta"] =float(np.mean([norm(bt[k]-bt[j]) for k,j in same]))
    # Scoring-only swap to isolate a potential classification channel, with training-derived groups.
    fixed_only=Params(p.pi,p.beta,np.broadcast_to(loadings(np.einsum("k,kij->ij",p.pi,p.D),4),p.A.shape))
    beta_pooled=np.array([np.average(p.beta[k:k+2],axis=0,weights=p.pi[k:k+2]) for k in (0,2)]).repeat(2,axis=0)
    within_fixed=Params(p.pi,beta_pooled,p.A)
    result["scoring_diagnostics"]={key:class_metrics(yt,policy.hermite(pa,9,d=test)["tau"],np.arange(4))
                                  for key,pa in (("covariance_equalized",fixed_only),("within_fixed_beta_equalized",within_fixed))}
    return result


def verify(cfg):
    archive,opts,d,y,truth,p=inputs(cfg["verification_rep"],cfg)
    init,diag=starts(d,p,cfg)
    pol=Precision(d,read(BASE_CONFIG))
    rng=np.random.default_rng(88147)
    results={}
    for name in ("C","D"):
        p=init[name]
        chart=CommonChart(p,2)
        x=chart.initial+rng.normal(scale=.002,size=len(chart.initial))
        origin=chart.decode(x)
        rule=rule_at(d,origin,pol,3)
        ll,g,C,M=chart.information(d,rule,x)
        diffs=[]
        for _ in range(4):
            v=rng.normal(size=len(x)); v/=np.linalg.norm(v)
            h=1e-5
            plus,minus=[rule.evaluate(chart.decode(x+sign*h*v),True) for sign in (1,-1)]
            dg=(chart.grad(plus)-chart.grad(minus))/(2*h)
            diffs.append(dict(score=float(abs((plus["ll"]-minus["ll"])/(2*h)-g@v)),
                              hessian=float(np.max(abs(dg+(C-M)@v)))))
        ge=geometry(origin,cfg)
        common=np.broadcast_to(origin.A[:1,:,:2],origin.A[:,:,:2].shape)
        degenerate=Params(origin.pi,origin.beta,np.concatenate((common,np.broadcast_to(origin.A[:1,:,2:],origin.A[:,:,2:].shape)),axis=-1))
        O=np.linalg.qr(rng.normal(size=(2,2)))[0]; R=np.linalg.qr(rng.normal(size=(4,2,2)))[0]
        rotated=np.concatenate((origin.A[:,:,:2]@O,origin.A[:,:,2:]@R),axis=-1)
        rotation_error=norm(rotated@rotated.swapaxes(-2,-1)-origin.D)
        passed=(len(x)==146 and ge["valid"] and not geometry(degenerate,cfg)["valid"] and rotation_error<1e-12 and
                max(max(v.values()) for v in diffs)<5e-6 and max(np.linalg.matrix_rank(D) for D in origin.D)==4)
        results[name]=dict(passed=bool(passed),dimension=len(x),errors=diffs,geometry=ge,rotation_error=rotation_error)
    B=init["B"]
    results["B"]=dict(passed=bool(np.linalg.matrix_rank(B.D).min()==4 and np.array_equal(B.beta,init["C"].beta)
                                   and np.linalg.eigvalsh(np.array(diag["proxy_covariance"])).min()>0),
                      proxy_rank=np.linalg.matrix_rank(np.array(diag["proxy_covariance"])).tolist(),diagnostics=diag)
    atomic_json(ROOT/"verification.json",results)
    if not all(x["passed"] for x in results.values()):
        raise ArithmeticError(results)
    print("Dataset 1 passed structural, degeneracy, and derivative checks.",flush=True)


def run(rep):
    cfg,core,settings=setup()
    historic,opts,d,y,truth,ordinary=inputs(rep,cfg)
    folder=ROOT/f"rep-{rep:02d}"
    folder.mkdir(parents=True,exist_ok=True)
    audit_id=digest(SPEC)
    seed=int(historic["seed"])
    started=perf_counter()
    init,diagnostics=starts(d,ordinary,cfg)
    setup_seconds=perf_counter()-started
    atomic_json(folder/"initialization.json",dict(rep=rep,seeds=[historic["data_seed"],historic["test_seed"],historic["init_seed"],seed],
                 A=as_dict(ordinary),arms={k:as_dict(v) for k,v in init.items()},diagnostics=diagnostics,seconds=setup_seconds))
    test,yt,_=simulate(historic["test_seed"],**dict(opts,n=read(STUDY)["test_n"]))
    for i,name in enumerate("ABCD"):
        path=folder/f"{name}.json"
        if path.exists():
            if read(path)["config_sha256"]!=audit_id:
                raise ValueError(f"Mismatched config for {path}.")
            continue
        tick=perf_counter()
        log=log_at(folder,name)
        policy=Precision(d,read(BASE_CONFIG))
        if name=="A":
            p=fitted(historic["p"])
            c=historic["certificate"]
            trace=dict(status=historic["run"]["joint"]["status"],seconds=historic["run"]["optimization_seconds"])
        else:
            p=init[name]
            log(dict(kind="initial",ll=policy.hermite(p,9)["ll"],config_sha256=audit_id),p)
            if name=="B":
                p,trace=fit(d,p,policy,core,seed,log)
                log(dict(kind="fit_endpoint",optimization=trace),p)
                cert=finish(p,policy,core,seed,log,trace["moves"])
                c=cert["certificate"]
                log(dict(kind="certificate",**cert),p)
            else:
                p,trace=structured.optimize(d,p,policy,cfg,settings,seed,log)
                log(dict(kind="fit_endpoint",optimization=trace),p)
                cert=structured.certify(d,p,policy,cfg,seed,log)
                c=cert
        fit_elapsed=perf_counter()-tick
        summary=assess(d,y,truth,test,yt,p,policy,seed)
        if name=="A" and abs(summary["train_ll"]-historic["recovery"]["train_ll"])>.15:
            raise ArithmeticError("Archived A failed common likelihood re-evaluation.")
        if name in "CD" and not geometry(p,cfg)["valid"]:
            raise ArithmeticError("Returned covariance factors left the specified regular chart.")
        nfit=historic["seconds"] if name=="A" else fit_elapsed+setup_seconds
        atomic_json(path,dict(rep=rep,arm=name,config_sha256=audit_id,certificate=c,p=as_dict(p),trace=trace,
                   assessment=summary,fit_audit_seconds=nfit,assessment_seconds=perf_counter()-tick-fit_elapsed,
                   incremental_seconds=perf_counter()-tick+(setup_seconds if name in "BCD" else 0),
                   total_seconds=nfit+perf_counter()-tick-fit_elapsed))
        print(f"Dataset {rep}, {name}, certified={c['certified']}, fit & audit {nfit:.1f} seconds",flush=True)
    return rep


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("verify","pilot"))
    parser.add_argument("--jobs",type=int,default=2)
    args=parser.parse_args()
    cfg,_,_=setup()
    ROOT.mkdir(parents=True,exist_ok=True)
    with threadpool_limits(limits=1):
        if args.mode=="verify":
            verify(cfg)
        else:
            if not all(x["passed"] for x in read(ROOT/"verification.json").values()):
                raise SystemExit("Correctness gate failed.")
            with ProcessPoolExecutor(max_workers=args.jobs) as pool:
                for f in as_completed([pool.submit(run,r) for r in cfg["replicates"]]):
                    f.result()
