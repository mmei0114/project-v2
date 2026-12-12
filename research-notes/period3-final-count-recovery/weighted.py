"""Damped Newton for the convex count-response M-step, with exact PX reduction."""
from time import perf_counter

import numpy as np
from scipy.linalg import cho_factor, cho_solve

from model import Params, curvature, logkernel, score


def class_objective(d, u, weight, scale):
    p, q, r = d.x.shape[-1], d.q, u.shape[-1]
    step = max(1, min(d.n, 300_000 // (u.shape[1] * d.y.shape[1])))
    batches = []
    for i in range(0, d.n, step):
        ix = slice(i, i + step)
        batches.append((d.x[ix], d.z[ix], u[ix], d.y[ix,None,:],
                        weight[ix,:,None] * d.mask[ix,None,:]))

    def evaluate(v, order=1):
        beta, A = v[:p], v[p:].reshape(q,r)
        obj, grad = 0., np.zeros(len(v))
        H = np.zeros((len(v),len(v))) if order==2 else None
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            for X,Z,U,Y,W in batches:
                eta = (X @ beta)[:,None,:]+U @ (Z @ A).swapaxes(-2,-1)
                positive = W > 0
                kernel = logkernel(d,eta,Y)
                if not np.isfinite(kernel[positive]).all():
                    return np.inf, grad, H
                def weighted(a):
                    return np.multiply(a,W,out=np.zeros_like(eta),where=positive)
                obj -= weighted(kernel).sum()
                if order:
                    err = weighted(score(d,eta,Y))
                    grad[:p] -= np.einsum("it,itp->p",err.sum(1),X)
                    grad[p:] -= (Z.swapaxes(-2,-1) @ (err.swapaxes(-2,-1) @ U)).sum(0).ravel()
                if order==2:
                    var = weighted(curvature(d,eta,Y))
                    summed = var.sum(1)
                    linear = var.swapaxes(1,2) @ U
                    pairs = (U[...,None]*U[:,:,None,:]).reshape(*U.shape[:2],r*r)
                    quadratic = (var.swapaxes(1,2) @ pairs).reshape(*summed.shape,r,r)
                    H[:p,:p] += np.einsum("itp,it,its->ps",X,summed,X,optimize=True)
                    cross = np.einsum("itp,itq,ita->pqa",X,Z,linear,optimize=True).reshape(p,-1)
                    H[:p,p:] += cross
                    H[p:,:p] += cross.T
                    H[p:,p:] += np.einsum("itq,its,itab->qasb",Z,Z,quadratic,optimize=True).reshape(q*r,q*r)
        return obj/scale, grad/scale, H/scale if order==2 else None
    return evaluate


def solve(objective, x, steps, tol):
    records = []
    for _ in range(steps):
        old, g, H = objective(x,2)
        residual = np.linalg.norm(g,np.inf)
        if not np.isfinite(old) or residual <= tol/3:
            break
        diagonal = np.sqrt(np.maximum(H.diagonal(),1e-14))
        scaled = H/diagonal[:,None]/diagonal[None,:]
        eig = np.linalg.eigvalsh(scaled)
        # Damping affects the direction only. The line search uses the original Q.
        regularizer = max(0., 1e-8-eig[0])
        factor = cho_factor(scaled+regularizer*np.eye(len(x)))
        direction = -cho_solve(factor,g/diagonal)/diagonal
        derivative = g @ direction
        moved = False
        for j in range(32):
            length = 2.**(-j)
            proposal = x + length*direction
            value,_,_ = objective(proposal,0)
            if value <= old + 1e-4*length*derivative:
                x, moved = proposal, True
                records.append(dict(objective=value,residual=float(residual),
                                    initial_objective=old,condition=float(eig[-1]/max(eig[0],1e-300)),
                                    damping=float(regularizer),backtracks=j))
                break
        if not moved:
            break
    return x,records


def m_step(d,old,points,weights,steps,px=False,tol=2e-6,weighted_reducer=None):
    start = perf_counter()
    K,q,r = old.A.shape
    p = old.beta.shape[-1]
    mass = np.array([w.sum() for w in weights])
    est = Params(mass/mass.sum(),old.beta.copy(),old.A.copy())
    psi = np.tile(np.eye(r),(K,1,1))
    errors, gains, traces = [], [], []
    for k,(u,w) in enumerate(zip(points,weights)):
        scale = d.mask.sum()*mass[k]/d.n
        objective = class_objective(d,u,w,scale)
        x = np.r_[old.beta[k],old.A[k].ravel()]
        before,_,_ = objective(x,0)
        best, trace = solve(objective,x,steps,tol)
        final,g,_ = objective(best)
        errors.append(float(np.linalg.norm(g,np.inf)))
        gains.append(float((before-final)*scale))
        traces.append(trace)
        est.beta[k],est.A[k] = best[:p],best[p:].reshape(q,r)
        if px:
            psi[k] = np.einsum("im,imj,iml->jl",w,u,u,optimize=True)/mass[k]
    return est,psi,dict(residual=max(errors),class_residuals=errors,glm_gain=sum(gains),
            fit_iterations=list(map(len,traces)),psi_eig=np.linalg.eigvalsh(psi).tolist(),
            count_m_step_traces=traces,count_m_step_seconds=perf_counter()-start)
