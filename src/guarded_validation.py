"""Frozen first-ten validation and paired ablations of the guarded algorithm."""
import argparse
from collections import OrderedDict
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
from time import perf_counter
import traceback

import numpy as np

from adaptive_mcem import adaptive_fit, fitted, pq_diagnostics
from convergence_reference import Rule, as_dict, moving_reference, residuals
from guarded_numerics import binary_mass, binary_weighted
from mcem import Kernel
from model import initialize, simulate
from study import atomic_json, learned_metrics

ROOT = Path("results/guarded-validation")
CONFIG = Path("configs/guarded_validation.json")


class BernoulliKernel(Kernel):
    def loglik(self,e):
        if e.ndim==2:
            return binary_mass(e[:,None,:],self.d.y,self.d.mask)[:,0]
        return binary_mass(e.swapaxes(0,1),self.d.y,self.d.mask).T


class Precision:
    """Two independent quadrature families for numerical decisions."""
    def __init__(self,d,cfg):
        self.d,self.cfg = d,cfg
        self.cache = OrderedDict()
        self.weighted = binary_weighted if d.family=="binary" else None
        self.mass = binary_mass if d.family=="binary" else None
        self.kernel = BernoulliKernel if d.family=="binary" else Kernel

    def hermite(self,p,order,derivative=False,d=None):
        d = self.d if d is None else d
        if d is not self.d:
            return Rule(d,p,0,0,hermite=order,mass_reducer=self.mass).evaluate(p,derivative)
        key = (order,derivative,p.pi.tobytes(),p.beta.tobytes(),p.A.tobytes())
        if key not in self.cache:
            self.cache[key] = Rule(d,p,0,0,hermite=order,mass_reducer=self.mass).evaluate(p,derivative)
            if len(self.cache)>48:
                self.cache.popitem(last=False)
        else:
            self.cache.move_to_end(key)
        return self.cache[key]

    def evaluate(self,p):
        return self.hermite(p,self.cfg["guard"]["hermite_orders"][0],True)

    def stationarity(self,p):
        order = self.cfg["guard"]["hermite_orders"][1]
        return dict(order=order,**residuals(self.d,p,self.hermite(p,order,True)))

    def _hermite_moves(self,old,new,force=False):
        g = self.cfg["guard"]
        audit = self.cfg["audit"]
        steps = []
        prev = None
        for order in g["hermite_orders"]:
            gain = self.hermite(new,order)["ll"]-self.hermite(old,order)["ll"]
            steps.append(dict(order=order,gain=gain))
            if prev is not None:
                margin = g["agreement_multiplier"]*abs(gain-prev)+g["margin"]
                if abs(gain-prev)<=audit["hermite_agreement"] and (not force or abs(gain)>margin):
                    break
            prev = gain
        a,b = steps[-2]["gain"],steps[-1]["gain"]
        margin = g["agreement_multiplier"]*abs(b-a)+g["margin"]
        return steps,margin

    def audit_move(self,old,new):
        steps,margin = self._hermite_moves(old,new)
        a,b = steps[-2]["gain"],steps[-1]["gain"]
        precise = abs(a-b)<=self.cfg["audit"]["hermite_agreement"]
        return dict(checks=steps,margin=margin,precision=precise,
                    consistent=bool(precise and min(a,b)>=-margin),
                    confirmed_decrease=bool(precise and max(a,b)<-margin))

    def check(self,d,old,new,seed):
        checked = []
        screen = self.audit_move(old,new)
        # Force the highest configured order when the sign remains numerically unresolved.
        steps,hm = (self._hermite_moves(old,new,force=True) if not screen["confirmed_decrease"]
                    else (screen["checks"],screen["margin"]))
        h = [v["gain"] for v in steps[-2:]]
        h_agrees = abs(h[0]-h[1])<=self.cfg["audit"]["hermite_agreement"]
        h_positive = h_agrees and min(h)>hm
        if not h_positive:
            return [dict(hermite=steps,hermite_margin=hm,gains=h,accepted=False,
                         reason="Hermite sign or agreement unresolved")]
        g = self.cfg["guard"]
        for power in g["rqmc_powers"]:
            gains, minimum = [], []
            for j in range(2):
                rule = Rule(d,old,power,seed+19*power+j,mass_reducer=self.mass)
                a,b = rule.evaluate(old),rule.evaluate(new)
                gains.append(b["ll"]-a["ll"])
                minimum.append(float(min(a["ess"].min(),b["ess"].min())))
            margin = g["agreement_multiplier"]*abs(gains[0]-gains[1])+g["margin"]
            cross = max(abs(x-h[-1]) for x in gains)
            accepted = (min(gains)>margin and min(minimum)>=g["min_importance_ess"] and
                        cross<=max(self.cfg["audit"]["hermite_agreement"],.15*abs(h[-1])))
            checked.append(dict(power=power,gains=gains,margin=margin,min_ess=minimum,
                                hermite=steps,hermite_margin=hm,cross_rule_difference=cross,
                                accepted=bool(accepted)))
            if accepted or max(gains)<-margin:
                break
        return checked

    def endpoint(self,p,seed):
        """Refine an independent end-of-fit integral, not an optimization objective."""
        a = self.cfg["audit"]
        hs = []
        for order in a["hermite_orders"]:
            e = self.hermite(p,order,True)
            hs.append(dict(order=order,ll=e["ll"],**residuals(self.d,p,e)))
            if len(hs)>=2 and abs(hs[-1]["ll"]-hs[-2]["ll"])<=a["hermite_agreement"]:
                break
        q = []
        for j,power in enumerate(a["rqmc_powers"]):
            e = Rule(self.d,p,power,seed+j,mass_reducer=self.mass).evaluate(p,True)
            q.append(dict(power=power,seed=seed+j,ll=e["ll"],ess_min=float(e["ess"].min()),
                          **residuals(self.d,p,e)))
        # Lower powers remain in the audit. A second high-order scramble resolves disagreement.
        if max(abs(x["ll"]-hs[-1]["ll"]) for x in q[-2:])>a["rqmc_agreement"]:
            power = a["rqmc_powers"][-1]
            e = Rule(self.d,p,power,seed+91,mass_reducer=self.mass).evaluate(p,True)
            q.append(dict(power=power,seed=seed+91,ll=e["ll"],ess_min=float(e["ess"].min()),
                          **residuals(self.d,p,e)))
        trusted = (abs(hs[-1]["ll"]-hs[-2]["ll"])<=a["hermite_agreement"]
                   and max(abs(x["ll"]-hs[-1]["ll"]) for x in q[-2:])<=a["rqmc_agreement"])
        return dict(hermite=hs,rqmc=q,trusted=bool(trusted))



def final_diagnosis(run, endpoint, ref, chains, n, lim):
    last = next((a for a in reversed(run["attempts"]) if a["route"]),None)
    qstat = last["diagnostics"]["q_gain"] if last else {}
    local = (run["status"]=="stable accepted updates" and chains[-1]["passed"] and last is not None
       and qstat.get("rhat") is not None and qstat.get("ess") is not None
       and qstat["rhat"]<=lim["rhat"] and qstat["ess"]>=lim["bulk_ess"]
       and last["mcse"]/n<=lim["q_mcse_per_subject"]
       and last["residual"]<=lim["m_step_score_per_visit"]
       and max(x["invariant"] for x in [endpoint["hermite"][-1],*endpoint["rqmc"][-2:]])<
           lim["legacy_score"])
    diff = ref["hermite"][-1]["ll"]-endpoint["hermite"][-1]["ll"]
    endpoint_range = [x["ll"] for x in [endpoint["hermite"][-1],*endpoint["rqmc"][-2:]]]
    ref_range = [x["ll"] for x in [ref["hermite"][-1],*ref["rqmc"][-2:]]]
    conservative_gap = max(ref_range)-min(endpoint_range)
    moves_ok = all(x["numerical_move"]["consistent"] for x in run["trajectory"])
    precise = endpoint["trusted"] and ref["trusted"]
    good_reference = max(x["invariant"] for x in [ref["hermite"][-1],*ref["rqmc"][-2:]])<lim["legacy_score"]
    return dict(local=bool(local), numerical=bool(precise), moves_ok=moves_ok,
                reference_stationary=bool(good_reference),reference_gap=diff,
                conservative_reference_gap=conservative_gap,
                certified=bool(local and precise and moves_ok and good_reference and
                               conservative_gap<=n*lim["reference_gap_per_subject"]))


def history(rep,scenario):
    if scenario=="main":
        path = Path(f"results/runs/main-{rep:02d}-mcem.json")
    else:
        path = Path(f"results/runs/{scenario}-{rep:02d}-mcem.json")
    return json.loads(path.read_text())


def one(rep,method,cfg,scenario="main"):
    root = ROOT if scenario=="main" else ROOT/scenario
    root.mkdir(parents=True,exist_ok=True)
    path = root/f"{method}-{rep:02d}.json"
    if path.exists():
        return str(path)
    attempt_path = path.with_suffix(".jsonl")
    attempt_path.write_text("")
    clock = perf_counter()
    row = history(rep,scenario)
    opts = row["settings"].copy()
    K,r = opts.pop("K"),opts.pop("r")
    start = cfg["start"]
    rec = row["starts"][start]
    seed = int(rec["sample_seed"])+13509
    meta = dict(rep=rep,start=start,method=method,scenario=scenario,
                data_seed=row["seeds"]["data"],init_seed=rec["init_seed"],seed=seed,
                protocol=cfg["protocol"],protocol_sha256=hashlib.sha256(CONFIG.read_bytes()).hexdigest())
    def write(r):
        with attempt_path.open("a") as file:
            file.write(json.dumps(r,allow_nan=False)+"\n")
    write(dict(kind="config",**meta))
    try:
        d,y,truth = simulate(meta["data_seed"],**opts)
        initial = initialize(d,K,r,meta["init_seed"],start)
        policy = Precision(d,cfg)
        p,run = adaptive_fit(d,initial,cfg,seed,method,write,policy=policy)
        # Separate atomic snapshot permits post-fit audit retry without refitting.
        snap = dict(**meta,p=as_dict(p),run=run,snapshot_elapsed=perf_counter()-clock)
        checkpoint = root/f"checkpoint-{method}-{rep:02d}.json"
        atomic_json(checkpoint,snap)
        return finish(snap,row,d,y,truth,opts,policy,cfg,path,clock)
    except Exception:
        atomic_json(path,dict(**meta,error=traceback.format_exc(),
                              status="execution error",total_time=perf_counter()-clock))
        return str(path)+" FAILED"


def finish(snap,row,d,y,truth,opts,policy,cfg,path,clock):
    p = fitted(snap["p"])
    seed = snap["seed"]
    run = snap["run"]
    endpoint = policy.endpoint(p,seed+16283)
    chains = pq_diagnostics(d,p,cfg,seed+30071)
    reftrace = []
    polished, _ = moving_reference(d,p,cfg["audit"]["reference_stages"],
                                  reftrace.append,mass_reducer=policy.mass)
    reference = policy.endpoint(polished,seed+50021)
    judge = final_diagnosis(run,endpoint,reference,chains,d.n,cfg["thresholds"])
    fit_seconds = perf_counter()-clock
    test,yt,_ = simulate(row["seeds"]["test"],**dict(opts,n=120))
    old = fitted(row["metrics"])
    # Reevaluate both methods with identical integration, labels used only for scoring.
    eval_fn = lambda dd,pa,s: policy.hermite(pa,9,d=dd)
    new_info = learned_metrics(d,y,truth,test,yt,p,seed,evaluate=eval_fn)
    old_info = learned_metrics(d,y,truth,test,yt,old,seed,evaluate=eval_fn)
    atomic_json(path,dict(**snap,endpoint=endpoint,reference=reference,reference_trace=reftrace,
                          reference_p=as_dict(polished),chains=chains,diagnosis=judge,
                          old=old_info,metrics=new_info,total_time=fit_seconds,
                          reporting_time=perf_counter()-clock-fit_seconds))
    return str(path)


def tasks(cfg,selection,ids):
    if selection=="primary":
        return [(r,"pxsquare","main") for r in cfg["primary_replicates"] if not ids or r in ids]
    if selection=="ablation":
        return [(r,m,"main") for r in cfg["ablation_replicates"] for m in cfg["ablation_arms"]
                if not ids or r in ids]
    if selection=="rollout":
        report = json.loads((ROOT/"summary.json").read_text())
        if not report["rollout"]["authorized"]:
            raise SystemExit("The prespecified rollout gate did not pass.")
        return ([(r,"pxsquare","main") for r in range(10,50)] +
                [(r,"pxsquare",s) for s in cfg["rollout"]["sensitivity_scenarios"] for r in range(3)])
    raise ValueError(selection)


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("group",choices=["primary","ablation","rollout"])
    cli.add_argument("--jobs",type=int,default=5)
    cli.add_argument("--rep",type=int,action="append")
    a = cli.parse_args()
    cfg = json.loads(CONFIG.read_text())
    ROOT.mkdir(parents=True,exist_ok=True)
    with ProcessPoolExecutor(max_workers=a.jobs) as pool:
        futures = [pool.submit(one,r,m,cfg,s) for r,m,s in tasks(cfg,a.group,a.rep)]
        for f in as_completed(futures):
            print(f.result(),flush=True)
