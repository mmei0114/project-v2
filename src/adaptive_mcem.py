"""Adaptive Gibbs/MH MCEM and PX-MCEM with an independent ascent check."""
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.optimize import linear_sum_assignment, minimize
from scipy.special import logsumexp
from scipy.stats import norm

from convergence_reference import (Chart, Rule, aligned, as_dict, audit, cov_change,
                                   m_step, reduce, residuals, sx)
from diagnostics import ess, rhat
from mcem import Kernel, categorical
from model import Params
from study import atomic_json


def bank(kernel, stream, draws, burn, chains):
    points, rb, mh = [], [], []
    for child in stream.spawn(chains):
        rng = np.random.default_rng(child)
        # Dispersed draws from the cached joint proposal, followed by corrected sweeps.
        initial = kernel.draw(categorical(kernel.label_proposal,rng),rng)
        u,w,_,acc,_,joint,_ = kernel.sample(rng,draws,burn,initial)
        points.append(u)
        rb.append(w)
        mh.append([float(acc.mean()),float(joint.mean())])
    return np.concatenate(points,axis=1),np.concatenate(rb,axis=2),np.mean(mh,axis=0)


def long_run_se(chains):
    """Conservative comparison of two nonoverlap batch scales and chain means."""
    C, M = chains.shape
    estimates = [float(chains.mean(1).std(ddof=1)/np.sqrt(C))]
    for b in [max(2,int(np.sqrt(M)/2)), max(3,int(np.sqrt(M)))]:
        batches = M//b
        if batches>=2:
            y = chains[:,:b*batches].reshape(C,batches,b).mean(2)
            estimates.append(float(np.sqrt(y.var(1,ddof=1).sum()/batches)/C))
    return max(estimates)


def delta(d,u,w,old,raw,psi):
    """Sweep differences in Q* before reduction. The base model sets Psi to I."""
    diff = np.zeros(u.shape[1])
    for k in range(len(old.pi)):
        L = np.linalg.cholesky(psi[k])
        logdet = 2*np.log(L.diagonal()).sum()
        base = d.x@old.beta[k]
        W0 = (d.z@old.A[k]).swapaxes(-2,-1)
        mean = d.x@raw.beta[k]
        W1 = (d.z@raw.A[k]).swapaxes(-2,-1)
        for j in range(0,u.shape[1],min(32,u.shape[1])):
            ix = slice(j,j+32)
            U = u[:,ix]
            lk = sx(mean[:,None,:]+U @ W1,d.y[:,None,:],d)
            lk -= sx(base[:,None,:]+U @ W0,d.y[:,None,:],d)
            z = U @ np.linalg.inv(L).T
            prior = -.5*(logdet+(z*z).sum(-1)-(U*U).sum(-1))
            logpi = np.log(raw.pi[k]/old.pi[k])
            diff[ix] += (((lk*d.mask[:,None,:]).sum(-1)+prior+logpi)*w[k,:,ix]).sum(0)
    return diff


def diagnostics(u,w,C,extra=None):
    """Trace statistics on a fixed scale: class mass and score energy by component."""
    tr = {}
    if extra is not None:
        tr["q_gain"] = extra
    sq = (u*u).sum(-1)
    for k,W in enumerate(w):
        tr[f"mass_{k+1}"] = W.mean(0)
        tr[f"energy_{k+1}"] = (W*sq).mean(0)
    out = {}
    for name,x in tr.items():
        a = x.reshape(C,-1)
        rr = rhat(a)
        ee = ess(a)
        out[name] = dict(rhat=rr,ess=ee,mcse=long_run_se(a),mean=float(a.mean()))
    return out


def paired_check(d,old,new,seed,powers=(8,9,10)):
    """Independent paired QMC checks of the observed objective, with numerical guards."""
    record = []
    for power in powers:
        gains, min_ess = [], []
        for j in range(2):
            rule = Rule(d,old,power,seed+19*power+j)
            a = rule.evaluate(old)
            b = rule.evaluate(new)
            gains.append(b["ll"]-a["ll"])
            min_ess.append(float(b["ess"].min()))
        # Replicate difference is a numerical sensitivity check, not a confidence bound.
        margin = 2*abs(gains[0]-gains[1])+.015
        accepted = bool(min(gains)>margin and min(min_ess)>=8)
        record.append(dict(power=power,gains=gains,margin=margin,min_ess=min_ess,
                           accepted=accepted))
        if accepted or max(gains)<-margin:
            break
    return record


def pack(p):
    return np.r_[np.log(p.pi[:-1]/p.pi[-1]),p.beta.ravel(),p.A.ravel()]


def unpack(x,shape):
    k = len(shape.pi)
    l = np.r_[x[:k-1],0.]
    j = k-1+shape.beta.size
    return Params(np.exp(l-logsumexp(l)),x[k-1:j].reshape(shape.beta.shape),
                  x[j:].reshape(shape.A.shape))


def extrapolate(d,old,mid,endpoint,seed,policy=None,guard_enabled=True):
    """Two accepted maps, with quotient alignment and an observed-likelihood governor."""
    x = pack(old)
    y = pack(aligned(old,mid))
    z = pack(aligned(old,endpoint))
    r = y-x
    v = z-2*y+x
    alpha = float(np.clip(np.linalg.norm(r)/max(np.linalg.norm(v),1e-12),1,4))
    checks = []
    while alpha>1.10:
        jump = unpack(x+2*alpha*r+alpha*alpha*v,old)
        if jump.pi.min()>.002 and np.linalg.svd(jump.A,compute_uv=False).min()>1e-6:
            check_seed = seed+len(checks)*643
            guard = (paired_check(d,endpoint,jump,check_seed,(8,9,10)) if policy is None else
                     policy.check(d,endpoint,jump,check_seed))
            accepted = guard[-1]["accepted"] or not guard_enabled
            checks.append(dict(alpha=alpha,guards=guard,accepted=accepted,
                               extrapolation_guard=guard_enabled))
            if accepted:
                return aligned(endpoint,jump),checks
        elif policy is not None:
            checks.append(dict(alpha=alpha,guards=[],accepted=False,reason="infeasible"))
        alpha = 1+.5*(alpha-1)
    return endpoint,checks


def covariance_ecme(d,p,seed,max_steps=6):
    """Short observed-likelihood loading block, holding the other MCEM updates fixed."""
    chart = Chart(p)
    A0 = chart.initial[-chart.mask.sum():].copy()
    vector = chart.initial.copy()
    def fun(A):
        vector[-len(A):] = A
        state = chart.decode(vector)
        e = Rule(d,state,0,0,hermite=5).evaluate(state,derivative=True)
        return -e["ll"]/d.n,-e["A"][chart.mask]/d.n
    opt = minimize(fun,A0,jac=True,method="L-BFGS-B",
                   options=dict(maxiter=max_steps,gtol=2e-4,ftol=1e-10,maxls=12))
    vector[-len(opt.x):] = opt.x
    candidate = aligned(p,chart.decode(vector))
    verification = paired_check(d,p,candidate,seed,(9,10,11))
    accepted = verification[-1]["accepted"]
    return (candidate if accepted else p),dict(guards=verification,accepted=accepted,
        iterations=int(opt.nit),evals=int(opt.nfev),status=str(opt.message))


def pq_diagnostics(d,p,cfg,seed):
    """Long held-out multi-chain diagnostic with reproducible entropy-quantile subjects."""
    dcfg, lim = cfg["draws"],cfg["thresholds"]
    q = Rule(d,p,9,seed+1).evaluate(p)
    ent = -(q["tau"]*np.log(np.maximum(q["tau"],1e-300))).sum(1)
    ids = np.unique(np.r_[np.argsort(ent)[np.rint(np.array([.10,.50,.90])*(d.n-1)).astype(int)],
                            np.argmax(q["tau"],axis=0)])
    z = d.take(ids)
    kn = Kernel(z,p)
    C = dcfg["chains"]
    source = np.random.SeedSequence(seed+2)
    stats = []
    for m in (256,512,1024,2048):
        u,w,acc = bank(kn,source,m, max(80,m//8),C)
        rows = diagnostics(u,w,C)
        for i,sub in enumerate(ids):
            k = int(np.argmax(q["tau"][sub]))
            for typ,vec in [("rb",w[k,i]),("score",u[i,:,0])]:
                chain = vec.reshape(C,-1)
                rows[f"{sub}-{typ}"] = dict(rhat=rhat(chain),ess=ess(chain),
                                             mcse=long_run_se(chain),mean=float(chain.mean()))
        passed = all(v["rhat"] is not None and v["ess"] is not None and
                     v["rhat"]<=lim["rhat"] and v["ess"]>=lim["bulk_ess"]
                     for v in rows.values())
        stats.append(dict(draws_per_chain=m,burn=max(80,m//8),ids=ids.tolist(),
                          rows=rows,passed=passed,acceptance=acc.tolist()))
        if passed:
            break
    return stats


def adaptive_fit(d,p,cfg,seed,method,write,policy=None,max_seconds=None,stop_after=None):
    clock = perf_counter()
    lim, bc = cfg["thresholds"], cfg["draws"]
    C = bc["chains"]
    small = bc["initial_per_chain"]
    px = method in ("pxmcem","pxsquare","pxecme","pxsquare_no_observed")
    acc = method in ("square","pxsquare","pxsquare_no_observed")
    guard_enabled = method!="pxsquare_no_observed"
    ecme = method=="pxecme"
    ec = cfg.get("ecme",dict(iterations=24,block_steps=6,max_blocks=5,interval=3,
                             grow_after_rescues=2))
    source = np.random.SeedSequence(seed)
    attempts, trajectory = [], []
    sample_count = 0
    training_work, guards_work = 0., 0.
    anchor = middle = None
    draws = small
    burn = bc["initial_burn"]
    status = "iteration budget exhausted"
    rescues = blocks = 0
    for a in range(cfg["iterations"]):
        if max_seconds is not None and perf_counter()-clock>=max_seconds:
            status = "wall-clock budget exhausted"
            break
        kernel = Kernel(d,p) if policy is None else policy.kernel(d,p)
        found = False
        look = 0
        while draws<=bc["max_per_chain"]:
            if max_seconds is not None and perf_counter()-clock>=max_seconds:
                status = "wall-clock budget exhausted"
                break
            look += 1
            t0 = perf_counter()
            u,w,train_accept = bank(kernel,source,draws,burn,C)
            if w.mean((1,2)).min()<.002:
                status = "component collapse"
                break
            candidate,psi,mstat = m_step(d,p,[u]*len(p.pi),w,45,px,
                                         lim["m_step_score_per_visit"],
                                         None if policy is None else policy.weighted)
            training_work += perf_counter()-t0
            if np.linalg.eigvalsh(psi).min()<=1e-8:
                status = "auxiliary covariance near boundary"
                break
            new = aligned(p,reduce(candidate,psi))
            check_valid = (mstat["residual"]<=lim["m_step_score_per_visit"] and
                           np.linalg.svd(new.A,compute_uv=False).min()>1e-6)
            del u,w
            v,wv,valid_accept = bank(kernel,source,draws,2*burn,C)
            sample_count += C*(2*draws+3*burn)*d.n
            diff = delta(d,v,wv,p,candidate,psi)
            gain = float(diff.mean())
            se = long_run_se(diff.reshape(C,-1))
            qs = diagnostics(v,wv,C,diff)
            del v,wv
            alpha = .05/(look*(look+1))
            z = float(norm.ppf(1-alpha))
            route = "Q" if check_valid and gain>z*se else None
            paired = []
            observed_gain = None
            # An already optimized stochastic proposal may improve likelihood even
            # when the complete-data gain is smaller than its Monte Carlo error.
            if check_valid and route is None:
                t0 = perf_counter()
                paired = (paired_check(d,p,new,seed+101*a+53*look) if policy is None else
                          policy.check(d,p,new,seed+101*a+53*look))
                guards_work += perf_counter()-t0
                if paired[-1]["accepted"] and guard_enabled:
                    route = "observed guard"
                    observed_gain = min(paired[-1]["gains"])
            row = dict(iteration=a+1,look=look,draws_per_chain=draws,burn=burn,
                       q_gain=gain,mcse=se,critical=z,q_lower=gain-z*se,q_upper=gain+z*se,
                       diagnostics=qs,train_accept=train_accept.tolist(),
                       valid_accept=valid_accept.tolist(),route=route,
                       observed_guard=paired,cov_change=cov_change(p,new),
                       elapsed=perf_counter()-clock,**mstat)
            attempts.append(row)
            write(dict(kind="attempt",**row))
            if route:
                found = True
                break
            if draws==bc["max_per_chain"]:
                status = "unresolved ascent at sampling cap" if check_valid else "M-step or rank check failed"
                break
            draws = min(bc["max_per_chain"],2*draws)
            if qs["q_gain"]["rhat"] is None or qs["q_gain"]["rhat"]>1.05:
                burn = min(80,2*burn)
        if not found:
            break
        square = []
        extra = None
        if acc and anchor is not None and middle is not None:
            t0 = perf_counter()
            new,square = extrapolate(d,anchor,middle,new,seed+37*a+21039,policy,guard_enabled)
            guards_work += perf_counter()-t0
            anchor=middle=None
        elif acc:
            anchor,middle = p,new
        if (ecme and a%ec["interval"]==1 and blocks<ec["max_blocks"] and
                (route=="observed guard" or gain/d.n<.015)):
            t0 = perf_counter()
            new,extra = covariance_ecme(d,new,seed+3211+503*a,ec["block_steps"])
            blocks += 1
            guards_work += perf_counter()-t0
        delta_D = cov_change(p,new)
        previous = p
        p = new
        e = (Rule(d,p,8,seed+77).evaluate(p,derivative=True) if policy is None else
             policy.evaluate(p))
        sc = residuals(d,p,e)
        outer = dict(iteration=a+1,ll=e["ll"],cov_change=delta_D,score=sc,
                     sq=square,ecme=extra,elapsed=perf_counter()-clock)
        if policy is not None:
            outer["p"] = as_dict(p)
            outer["numerical_move"] = policy.audit_move(previous,p)
        trajectory.append(outer)
        write(dict(kind="accepted",**outer))
        window = trajectory[-lim["stable_updates"]:]
        recent = [x for x in attempts if x["route"]][-lim["stable_updates"]:]
        small_updates = (len(window)==lim["stable_updates"] and
                         all(x["cov_change"]<lim["recent_covariance_change"] for x in window)
                         and all(abs(x["q_gain"])+x["critical"]*x["mcse"] <
                                 d.n*lim["recent_q_gain_per_subject"] for x in recent))
        if small_updates and sc["invariant"]<lim["legacy_score"]:
            if policy is None:
                evidence = audit(d,p,[10,11],seed+73097+a)
                precise = max(x["invariant"] for x in evidence)<lim["legacy_score"]
            else:
                evidence = [policy.stationarity(p)]
                qstat = recent[-1]["diagnostics"]["q_gain"]
                precise = (qstat["rhat"] is not None and qstat["rhat"]<=lim["rhat"]
                           and qstat["ess"] is not None and qstat["ess"]>=lim["bulk_ess"]
                           and recent[-1]["mcse"]/d.n<=lim["q_mcse_per_subject"]
                           and evidence[-1]["invariant"]<lim["legacy_score"]
                           and all(x["numerical_move"]["consistent"] for x in window))
            if precise:
                status = "stable accepted updates"
                break
            if policy is not None:
                draws = min(bc["max_per_chain"],2*draws)
                continue
        if stop_after is not None and stop_after(trajectory,recent):
            status = "joint refinement trigger"
            break
        # Drop a level after a decisive check, retain it near the noise floor.
        rescues = rescues+1 if route=="observed guard" else 0
        if (policy is not None and rescues>=cfg["growth"]["consecutive_rescues"]
                and observed_gain/d.n<cfg["growth"]["max_subject_observed_gain"]):
            draws = min(bc["max_per_chain"],2*draws)
            rescues = 0
        elif ecme and rescues>=ec["grow_after_rescues"]:
            draws = min(bc["max_per_chain"],2*draws)
            rescues = 0
        elif route=="Q" and gain>4*se:
            draws = max(small,draws//2)
        elif route=="observed guard" and delta_D<lim["recent_covariance_change"]:
            draws = min(bc["max_per_chain"],2*draws)
    return p,dict(status=status, attempts=attempts, trajectory=trajectory,
                  sample_count=sample_count, training_seconds=training_work,
                  pair_check_seconds=guards_work,time=perf_counter()-clock)


def fitted(x):
    return Params(*[np.array(x[k]) for k in ("pi","beta","A")])


def compare_references(d,p,rep,start,terminal,cfg):
    references = []
    for s in cfg["starts"]:
        path = Path(f"results/convergence/ghref-{rep}-{s}.json")
        if path.exists():
            row = json.loads(path.read_text())
            v = fitted(row["p"])
            distance = np.linalg.norm(p.D[:,None]-v.D[None],axis=(-2,-1))
            distance += np.linalg.norm(p.beta[:,None]-v.beta[None],axis=-1)
            j = linear_sum_assignment(distance)[1]
            rg = [b["ll"]-a["ll"] for a,b in zip(terminal,row["audit"])]
            references.append(dict(start=s,gaps=rg,
                comparable=bool(max(abs(diff) for diff in rg)<=cfg["thresholds"]["reference_gap_per_subject"]*d.n),
                reference_score=row["gh"]["invariant"],
                aligned_D_change=cov_change(v.take(j),p)))
    return references


def experiment(rep,s,cfg,method):
    from convergence_experiment import OUT, data, logger
    path = OUT/f"{method}-{rep}-{s}.json"
    if path.exists():
        return str(path)
    row,d,p,rec,archived = data(rep,s)
    if method=="pxecme":
        assert row["selected"]==s
        p = archived.take(np.argsort(row["metrics"]["label_permutation"]))
        cfg = dict(cfg,iterations=cfg.get("ecme",{}).get("iterations",24))
    seed = int(rec["sample_seed"]+13509)
    write = logger(path.with_suffix(".jsonl"))
    clock = perf_counter()
    p,run = adaptive_fit(d,p,cfg,seed,method,write)
    terminal = audit(d,p,cfg["audit_powers"],seed+16293)
    diag = pq_diagnostics(d,p,cfg,seed+52817)
    refs = compare_references(d,p,rep,s,terminal,cfg)
    lim = cfg["thresholds"]
    last = next((x for x in reversed(run["attempts"]) if x["route"]),None)
    local = bool(run["status"]=="stable accepted updates" and diag[-1]["passed"] and
                 last and last["mcse"]/d.n<=lim["q_mcse_per_subject"] and
                 max(a["invariant"] for a in terminal)<lim["legacy_score"])
    near = bool(len(refs)==len(cfg["starts"]) and all(x["reference_score"]<lim["legacy_score"]
                 for x in refs) and max(abs(x) for x in max(
                 refs,key=lambda entry:np.mean(entry["gaps"]))["gaps"])<=
                 lim["reference_gap_per_subject"]*d.n)
    atomic_json(path,dict(rep=rep,start=s,seed=seed,method=method,data_seed=row["seeds"]["data"],
                         init_seed=rec["init_seed"],archived_ll=rec["likelihood"],p=as_dict(p),
                         terminal=terminal,diag=diag,ref=refs,locally_certified=local,
                         reference_agrees=near,certified=local and near,
                         total_time=perf_counter()-clock,**run))
    return str(path)
