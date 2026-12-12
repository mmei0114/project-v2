"""Observed-likelihood optimization for common plus specific covariance."""
from time import perf_counter

import numpy as np
from scipy.optimize import minimize

from convergence_reference import cov_change
from joint_validation import high_values
from oracle_attribution import local_step, rule_at
from covariance import CommonChart, geometry


def get_direction(d,p,policy,cfg,order):
    chart=CommonChart(p,cfg["dimensions"]["r0"])
    x=chart.initial
    p=chart.decode(x)
    ll,g,complete,missing=chart.information(d,rule_at(d,p,policy,order))
    diagnostics,scale,H,z,basis=local_step(chart,x,g,complete,missing)
    return chart,p,g,diagnostics,scale,H,z,basis,ll


def optimize(d,p,policy,cfg,settings,seed,log):
    started=perf_counter()
    states=[]
    status="update budget exhausted"
    stop=cfg["seconds"]
    for i in range(cfg["updates"]):
        if perf_counter()-started>=stop:
            status="wall-clock budget exhausted"
            break
        found=False
        for order in cfg["proposal_orders"]:
            chart,p,g,diag,scale,_,z,basis,ll=get_direction(d,p,policy,cfg,order)
            x=chart.initial
            log(dict(kind="direction",iteration=i,order=order,ll=ll,**diag,elapsed=perf_counter()-started))
            if (order==cfg["proposal_orders"][-1] and diag["quadratic_gain"] is not None and
                diag["quadratic_gain"]<.025 and diag["score"]<.5*cfg["scaled_score_max"] and
                diag["covariance_change"]<.8*cfg["covariance_change_max"]):
                status="stationarity screen"
                break
            floor=max(settings["absolute_eigen_floor"],settings["relative_eigen_floor"]*z[-1])
            dx=(basis@((basis.T@(g/scale))/np.maximum(z,floor)))/scale
            dx*=min(1.,settings["radius"]/max(1e-14,np.linalg.norm(dx)))
            slope=float(g@dx)
            for j in range(settings["max_backtracks"]):
                if perf_counter()-started>=stop:
                    break
                length=2.**-j
                candidate=chart.decode(x+length*dx)
                shape=geometry(candidate,cfg)
                gain=None
                checks=[]
                if shape["valid"]:
                    h=settings["check_order"]
                    gain=policy.hermite(candidate,h)["ll"]-policy.hermite(p,h)["ll"]
                    if gain>max(0.,settings["armijo"]*length*slope):
                        checks=policy.check(d,p,candidate,seed+i*839+j*123+10001*order)
                found=bool(checks and checks[-1]["accepted"])
                log(dict(kind="trial",iteration=i,order=order,backtrack=j,gain=gain,checks=checks,
                         accepted=found,geometry=shape,elapsed=perf_counter()-started))
                if found:
                    move=dict(kind="accepted",iteration=i,order=order,gain=gain,
                              covariance_change=cov_change(p,candidate),elapsed=perf_counter()-started)
                    states.append(move)
                    p=candidate
                    log(move,p)
                    break
                if checks and gain<policy.cfg["guard"]["margin"]:
                    break
            if found or perf_counter()-started>=stop:
                break
        if not found:
            if status!="stationarity screen":
                status="wall-clock budget exhausted" if perf_counter()-started>=stop else "observed ascent unresolved"
            break
    return p,dict(status=status,seconds=perf_counter()-started,accepted=states)


def reference(d,p,policy,cfg,log):
    for order,maxiter in cfg["reference_stages"]:
        chart=CommonChart(p,cfg["dimensions"]["r0"])
        def objective(x):
            est=chart.decode(x)
            if not geometry(est,cfg)["valid"]:
                return 1e100,np.zeros_like(x)
            ev=rule_at(d,est,policy,order).evaluate(est,True)
            return -ev["ll"]/d.n,-chart.grad(ev)/d.n
        def record(x):
            log(dict(kind="reference_iteration",order=order,coordinate_norm=float(np.linalg.norm(x-chart.initial))))
        fit=minimize(objective,chart.initial,jac=True,method="L-BFGS-B",callback=record,
                     options=dict(maxiter=maxiter,gtol=8e-5,ftol=1e-12,maxls=16))
        candidate=chart.decode(fit.x)
        log(dict(kind="reference_stage",order=order,ll=float(-fit.fun*d.n),status=str(fit.message),nfev=int(fit.nfev)),candidate)
        if geometry(candidate,cfg)["valid"]:
            p=candidate
    return p


def certify(d,p,policy,cfg,seed,log):
    start=perf_counter()
    shape=geometry(p,cfg)
    endpoint=policy.endpoint(p,seed)
    rows=[]
    scales=[]
    matrices=[]
    for order in cfg["certificate_orders"]:
        chart,origin,g,diag,scale,H,z,basis,ll=get_direction(d,p,policy,cfg,order)
        row=dict(order=order,ll=ll,**diag)
        rows.append(row)
        scales.append(scale)
        matrices.append(H)
        log(dict(kind="information",**row))
    ratio=scales[0]/scales[1]
    error=float(np.linalg.norm(ratio[:,None]*matrices[0]*ratio[None,:]-matrices[1],2))
    lower=rows[-1]["information_min"]-2*error
    polished=reference(d,p,policy,cfg,log)
    ref=policy.endpoint(polished,seed+14921)
    gap=max(0.,max(x["ll"] for x in high_values(ref))-min(x["ll"] for x in high_values(endpoint)))
    checks=dict(integrals=bool(endpoint["trusted"] and ref["trusted"] and
                     abs(rows[-1]["ll"]-endpoint["hermite"][-1]["ll"])<=policy.cfg["audit"]["hermite_agreement"]),
                regular_interior=shape["valid"],score=all(x["score"]<cfg["scaled_score_max"] for x in rows),
                information=bool(lower>0.),
                local_step=all(x["quadratic_gain"] is not None and x["quadratic_gain"]<cfg["local_gain_max"] and
                               x["covariance_change"]<cfg["covariance_change_max"] for x in rows),
                reference_gap=bool(gap<=d.n*cfg["max_reference_gap_per_subject"]))
    result=dict(certified=all(checks.values()),checks=checks,geometry=shape,endpoint=endpoint,curvature=rows,
                reference=ref,gap=gap,information_lower=lower,information_error=error,seconds=perf_counter()-start)
    log(dict(kind="certificate",**result),p)
    return result
