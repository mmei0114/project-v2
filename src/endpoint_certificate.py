"""Algorithm-independent certification of a fixed, reduced mixture parameter."""
import numpy as np

from adaptive_mcem import bank, delta, diagnostics, pq_diagnostics
from convergence_reference import Chart, Rule, aligned, as_dict, cov_change, m_step, reduce
from joint_information import louis, scaled_information
from joint_validation import high_values


def displacement(a,b):
    """Componentwise relative motion in observable parameters."""
    b = aligned(a,b)
    norm = np.linalg.norm
    return dict(pi=float(np.max(abs(a.pi-b.pi))),
                beta=float(np.max(norm(a.beta-b.beta,axis=1)/np.maximum(1.,norm(a.beta,axis=1)))),
                covariance=cov_change(a,b),
                loading_aligned=float(np.max(norm(a.A-b.A,axis=(1,2))/
                                            np.maximum(1.,norm(a.A,axis=(1,2))))))


def fixed_map(d,p,policy,order,steps):
    """Apply one approximate PX-EM map to p, without changing p."""
    rule = Rule(d,p,0,0,hermite=order,mass_reducer=policy.mass)
    before = rule.evaluate(p,posterior=True)
    raw,psi,m = m_step(d,p,rule.u,before["weights"],steps,True,
                       policy.cfg["thresholds"]["m_step_score_per_visit"],policy.weighted)
    mass = before["tau"].sum(0)
    r = p.A.shape[-1]
    prior_gain = -.5*np.dot(mass,np.linalg.slogdet(psi)[1]+r-np.trace(psi,axis1=1,axis2=2))
    q_gain = float(m["glm_gain"]+mass@np.log(raw.pi/p.pi)+prior_gain)
    fitted = aligned(p,reduce(raw,psi))
    return fitted,raw,psi,dict(order=order,anchor_likelihood=before["ll"],
                              q_gain=q_gain,step=displacement(p,fitted),
                              auxiliary_min=float(np.linalg.eigvalsh(psi).min()),**m)


def paired_map_audit(d,p,new,policy,orders,rqmc_power,seed):
    hermite = [policy.hermite(new,h)["ll"]-policy.hermite(p,h)["ll"] for h in orders]
    q, min_ess = [], []
    for j in range(2):
        rule = Rule(d,p,rqmc_power,seed+j,mass_reducer=policy.mass)
        old,next_ = rule.evaluate(p),rule.evaluate(new)
        q.append(next_["ll"]-old["ll"])
        min_ess.append(float(min(old["ess"].min(),next_["ess"].min())))
    a = policy.cfg["audit"]
    reliable = (abs(hermite[-1]-hermite[-2])<=a["hermite_agreement"] and
                max(abs(np.array(q)-hermite[-1]))<=a["hermite_agreement"] and
                min(min_ess)>=policy.cfg["guard"]["min_importance_ess"])
    spread = max(hermite+q)-min(hermite+q)
    upper = max(hermite+q)+2*spread+policy.cfg["guard"]["margin"]
    return dict(hermite=hermite,orders=orders,rqmc=q,rqmc_power=rqmc_power,ess_min=min_ess,
                upper=upper,reliable=bool(reliable))


def deterministic(d,p,policy,settings,seed,write):
    orders = settings["map_orders"]
    arms = []
    for h in orders:
        new,raw,psi,row = fixed_map(d,p,policy,h,settings["map_mstep_steps"])
        arms.append((new,raw,psi,row))
        write(dict(kind="fixed_map",params=as_dict(new),**row))
    a,b = arms[-2:]
    spread = displacement(a[0],b[0])
    audits = paired_map_audit(d,p,b[0],policy,orders,settings["map_rqmc_power"],seed)
    limit = policy.cfg["thresholds"]
    moves = ("beta","pi","covariance")
    tolerance = limit["recent_covariance_change"]
    fixed = (max(max(arm[-1]["step"][key] for key in moves) for arm in arms)<tolerance and
             max(spread[k] for k in moves)<=settings["map_agreement_fraction"]*tolerance and
             all(arm[-1]["residual"]<=limit["m_step_score_per_visit"] and
                 arm[-1]["auxiliary_min"]>1e-8 and
                 -policy.cfg["guard"]["margin"]<=arm[-1]["q_gain"]<=
                 d.n*limit["recent_q_gain_per_subject"] for arm in arms) and
             audits["reliable"] and audits["upper"]<=d.n*limit["recent_q_gain_per_subject"])
    result = dict(maps=[x[-1] for x in arms],difference=spread,likelihood=audits,passed=bool(fixed))
    write(dict(kind="fixed_map_audit",**result))
    return result,b[1],b[2]


def curvature(d,p,policy,orders):
    chart = Chart(p)
    current = chart.decode(chart.initial)
    rows,matrices = [],[]
    for h in orders:
        rule = Rule(d,current,0,0,hermite=h,mass_reducer=policy.mass)
        ll,g,c,m = louis(d,current,chart,rule)
        scale,I = scaled_information(c,m)
        vals = np.linalg.eigvalsh(I)
        rows.append(dict(order=h,ll=ll,identified_scaled_score=float(np.linalg.norm(g/scale,np.inf)),
                         eigen_min=float(vals[0]),eigen_max=float(vals[-1])))
        matrices.append((I,scale))
    a,s = matrices[-2]
    b,t = matrices[-1]
    # Compare the two information matrices in the same high-order coordinate scaling.
    diff = (s/t)[:,None]*a*(s/t)[None,:]-b
    error = float(np.linalg.norm(diff,2))
    lower = rows[-1]["eigen_min"]-2*error
    return dict(orders=rows,quadrature_difference=error,lower=lower,passed=bool(lower>0.))


def terminal_chains(d,p,raw,psi,q_approx,policy,settings,seed,write):
    """Monitor a frozen PX proposal at fixed p using a fresh full-data chain bank."""
    cfg,limit = policy.cfg,policy.cfg["thresholds"]
    local = pq_diagnostics(d,p,cfg,seed)
    write(dict(kind="terminal_subject_chains",levels=local))
    full = []
    stream = np.random.SeedSequence(seed+8641)
    C = cfg["draws"]["chains"]
    kernel = policy.kernel(d,p)
    for m in settings["diagnostic_draws"]:
        u,w,acceptance = bank(kernel,stream,m,max(80,m//8),C)
        q = delta(d,u,w,p,raw,psi)
        stat = diagnostics(u,w,C,q)["q_gain"]
        tolerance = d.n*limit["q_mcse_per_subject"]
        passed = (stat["rhat"] is not None and stat["rhat"]<=limit["rhat"] and
                  stat["ess"] is not None and stat["ess"]>=limit["bulk_ess"] and
                  stat["mcse"]<=tolerance and abs(stat["mean"]-q_approx)<=
                  max(tolerance,3*stat["mcse"]))
        row = dict(draws=m,burn=max(80,m//8),q=stat,reference=q_approx,
                   mh_acceptance=acceptance.tolist(),passed=bool(passed))
        full.append(row)
        write(dict(kind="terminal_full_chains",**row))
        if passed:
            break
    return dict(subject=local,full=full,passed=bool(local[-1]["passed"] and full[-1]["passed"]))


def judge(d,p,endpoint,reference,fixed,info,chains,moves,lim):
    end,ref = high_values(endpoint),high_values(reference)
    gap = max(x["ll"] for x in ref)-min(x["ll"] for x in end)
    criteria = dict(
        independent_likelihood=bool(endpoint["trusted"] and reference["trusted"] and
                                    abs(endpoint["hermite"][-1]["ll"]-
                                        info["orders"][-1]["ll"])<=.15),
        identifiable_score=bool(max(x["invariant"] for x in end)<lim["legacy_score"] and
                                max(x["horizontal_per_visit"] for x in end)<lim["legacy_score"]),
        interior=bool(p.pi.min()>.002 and np.linalg.svd(p.A,compute_uv=False).min()>1e-6),
        observed_information=info["passed"],deterministic_px=fixed["passed"],
        independent_chains=chains["passed"],
        local_reference=bool(gap<=d.n*lim["reference_gap_per_subject"] and
                             max(x["invariant"] for x in ref)<lim["legacy_score"]),
        accepted_move_audit=bool(moves))
    return dict(criteria=criteria,certified=all(criteria.values()),conservative_gap=gap,
                observed_score=max(x["horizontal_per_visit"] for x in end),
                invariant_score=max(x["invariant"] for x in end))
