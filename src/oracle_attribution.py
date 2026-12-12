"""Block-constrained likelihood calculations for the parameter-attribution diagnostic."""
from dataclasses import dataclass
from time import perf_counter

import numpy as np
from scipy.optimize import minimize

from convergence_reference import Chart, Rule, cov_change
from joint_information import louis, scaled_information
from joint_validation import high_values


@dataclass(frozen=True)
class FreeBlocks:
    beta: bool = True
    covariance: bool = True
    pi: bool = True


class RestrictedChart:
    """Restrict a full-rank loading chart to an affine slice of free coordinates."""
    def __init__(self, p, free):
        self.chart = Chart(p)
        k = len(p.pi) - 1
        beta_end = k + p.beta.size
        self.indices = np.r_[np.full(k, free.pi), np.full(p.beta.size, free.beta),
                             np.full(len(self.chart.initial) - beta_end, free.covariance)]
        self.initial = self.chart.initial[self.indices]

    def decode(self, x):
        ambient = self.chart.initial.copy()
        ambient[self.indices] = x
        return self.chart.decode(ambient)

    def score(self, evaluation):
        return self.chart.grad(evaluation)[self.indices]


def information(d, chart, rule, x=None):
    p = chart.decode(chart.initial if x is None else x)
    ll, g, complete, missing = louis(d, p, chart.chart, rule)
    mask = np.ix_(chart.indices, chart.indices)
    return ll, g[chart.indices], complete[mask], missing[mask]


def rule_at(d, p, policy, order):
    return Rule(d, p, 0, 0, hermite=order, mass_reducer=policy.mass)


def interior(p, cfg):
    return bool(np.min(p.pi) > cfg["lambda_min_mix"] and
                np.min(np.linalg.svd(p.A, compute_uv=False)) > 1e-6)


def local_step(chart, x, g, complete, missing):
    scale, H = scaled_information(complete, missing)
    z, basis = np.linalg.eigh(H)
    gscaled = g / scale
    record = dict(score=float(np.max(np.abs(gscaled))), information_min=float(z[0]),
                  quadratic_gain=None, covariance_change=None)
    if z[0] > 0.0:
        correction = (basis @ ((basis.T @ gscaled) / z)) / scale
        record.update(quadratic_gain=float(g@correction/2),
                      covariance_change=cov_change(chart.decode(x), chart.decode(x+correction)))
    return record, scale, H, z, basis


def optimize(d, p, free, policy, cfg, seed, log):
    start = perf_counter()
    settings = cfg["newton"]
    requirements = cfg["certificate"]
    accepted = []
    status = "update budget exhausted"
    for it in range(cfg["max_updates"]):
        if perf_counter()-start >= cfg["soft_seconds"]:
            status = "wall-clock budget exhausted"
            break
        chart = RestrictedChart(p, free)
        x = chart.initial
        origin = chart.decode(x)
        found = False
        for order in cfg["joint_orders"]:
            rule = rule_at(d, origin, policy, order)
            ll, g, complete, missing = information(d, chart, rule)
            record, scale, _, z, basis = local_step(chart, x, g, complete, missing)
            log(dict(kind="direction", update=it, order=order, ll=ll, **record,
                     elapsed=perf_counter()-start))
            if (order == cfg["joint_orders"][-1] and record["quadratic_gain"] is not None and
                record["score"] < requirements["scaled_score"]*.5 and
                record["quadratic_gain"] < min(.025, requirements["local_gain_nats"]) and
                record["covariance_change"] < requirements["local_covariance_change"]*.8):
                status = "stationarity screen"
                break
            floor = max(settings["absolute_eigen_floor"], settings["relative_eigen_floor"] * z[-1])
            direction = (basis @ ((basis.T @ (g/scale))/np.maximum(z, floor)))/scale
            direction *= min(1., settings["radius"]/max(1e-14,np.linalg.norm(direction)))
            slope = float(g@direction)
            for backtrack in range(settings["max_backtracks"]):
                if perf_counter()-start >= cfg["soft_seconds"]:
                    break
                length = 2.**-backtrack
                candidate = chart.decode(x+length*direction)
                feasible = interior(candidate,cfg)
                gain = None
                if feasible:
                    low = settings["check_order"]
                    gain = policy.hermite(candidate,low)["ll"]-policy.hermite(origin,low)["ll"]
                checks = []
                if gain is not None and gain>max(0.,settings["armijo"]*length*slope):
                    checks = policy.check(d,origin,candidate,seed+601*it+37*backtrack+10001*order)
                found = bool(checks and checks[-1]["accepted"])
                log(dict(kind="trial", update=it, order=order, backtrack=backtrack,
                         gain=gain, feasible=feasible, guard=checks, accepted=found,
                         elapsed=perf_counter()-start))
                if found:
                    p = candidate
                    move = dict(kind="accepted", update=it, order=order, gain=gain,
                                covariance_change=cov_change(origin,p), elapsed=perf_counter()-start)
                    accepted.append(move)
                    log(move,p)
                    break
                if checks and gain < policy.cfg["guard"]["margin"]:
                    break
            if found or perf_counter()-start >= cfg["soft_seconds"]:
                break
        if not found:
            if status != "stationarity screen":
                status = ("wall-clock budget exhausted" if perf_counter()-start >= cfg["soft_seconds"]
                          else "observed ascent unresolved")
            break
    return p,dict(status=status, seconds=perf_counter()-start, accepted=accepted)


def reference(d, p, free, policy, cfg, log):
    """Direct BFGS polishing on the same feasible coordinates with refreshed nodes."""
    for order,budget in cfg["reference_stages"]:
        chart = RestrictedChart(p,free)
        def objective(x):
            candidate = chart.decode(x)
            if not interior(candidate,cfg):
                return 1e100,np.zeros_like(x)
            ev = rule_at(d,candidate,policy,order).evaluate(candidate,True)
            return -ev["ll"]/d.n,-chart.score(ev)/d.n
        def trace(x):
            log(dict(kind="reference_iteration",order=order,coordinate_norm=float(np.linalg.norm(x-chart.initial))))
        result = minimize(objective,chart.initial,jac=True,method="L-BFGS-B",callback=trace,
                          options=dict(maxiter=budget,gtol=8e-5,ftol=1e-12,maxls=16))
        candidate = chart.decode(result.x)
        log(dict(kind="reference_stage",order=order,status=str(result.message),nfev=int(result.nfev),
                 ll=float(-result.fun*d.n)),candidate)
        if interior(candidate,cfg):
            p = candidate
    return p


def certify(d, p, free, policy, cfg, seed, log):
    start = perf_counter()
    chart = RestrictedChart(p,free)
    p = chart.decode(chart.initial)
    endpoint = policy.endpoint(p,seed)
    cutoffs = cfg["certificate"]
    rows, scale, H = [],[],[]
    for order in cfg["audit_orders"]:
        ll,g,complete,missing = information(d,chart,rule_at(d,p,policy,order))
        record, diagonal, matrix, _, _ = local_step(chart,chart.initial,g,complete,missing)
        record.update(order=order,ll=ll)
        rows.append(record)
        scale.append(diagonal)
        H.append(matrix)
        log(dict(kind="endpoint_information",**record))
    ratio = scale[0]/scale[1]
    op_error = float(np.linalg.norm(H[0]*ratio[:,None]*ratio[None,:]-H[1],2))
    info_lower = rows[-1]["information_min"]-2*op_error
    target = reference(d,p,free,policy,cfg,log)
    target_audit = policy.endpoint(target,seed+2093)
    upper = max(x["ll"] for x in high_values(target_audit))
    lower = min(x["ll"] for x in high_values(endpoint))
    gap = max(0.,upper-lower)
    check = dict(independent_likelihood=bool(endpoint["trusted"] and target_audit["trusted"] and
                     abs(rows[-1]["ll"]-endpoint["hermite"][-1]["ll"]) <= policy.cfg["audit"]["hermite_agreement"]),
                 interior=interior(p,cfg),
                 projected_score=all(r["score"] < cutoffs["scaled_score"] for r in rows),
                 positive_information=bool(info_lower > 0.),
                 local_step=all(r["quadratic_gain"] is not None and r["quadratic_gain"] < cutoffs["local_gain_nats"] and
                                r["covariance_change"] < cutoffs["local_covariance_change"] for r in rows),
                 reference_gap=bool(gap <= d.n*cutoffs["reference_gap_per_subject"]))
    result = dict(certified=all(check.values()),checks=check,curvature=rows,information_lower=info_lower,
                  information_error=op_error, endpoint=endpoint, reference=target_audit,
                  gap=gap, seconds=perf_counter()-start)
    log(dict(kind="certificate",**result),p)
    return p,result
