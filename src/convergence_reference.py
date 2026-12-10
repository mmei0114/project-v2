"""Quadrature EM and frozen-node likelihood references for the convergence study."""
from time import perf_counter

import numpy as np
from scipy.linalg import qr
from scipy.optimize import minimize
from scipy.special import chdtri, gammaln, logsumexp, ndtri, roots_hermitenorm
from scipy.stats import qmc

from mcem import m_objective
from model import DF, Params, constants, logkernel, mode_geometry, predictors, score


def as_dict(p):
    return {key: getattr(p,key).tolist() for key in ("pi","beta","A")}


def cov_change(a, b):
    return float(max(np.linalg.norm(b.D-a.D,axis=(1,2)) /
                     np.maximum(np.linalg.norm(a.D,axis=(1,2)),1e-10)))


def aligned(origin, proposed):
    """Procrustes coordinates; each component keeps its likelihood and covariance."""
    U, _, V = np.linalg.svd(proposed.A.swapaxes(1,2) @ origin.A)
    return Params(proposed.pi, proposed.beta, proposed.A @ (U@V))


def sx(e, y, d):
    if d.family == "binary":
        x = (1.-2*y)*e
        return -np.maximum(x,0.) - np.log1p(np.exp(-abs(x)))
    return logkernel(d,e,y)


class Rule:
    """Adaptive Student-t proposal locations frozen for derivatives and line searches."""
    def __init__(self, d, anchor, power, seed, hermite=None, mass_reducer=None):
        self.d = d
        self.mass_reducer = mass_reducer if d.family=="binary" else None
        base, W = predictors(d,anchor)
        r = anchor.A.shape[-1]
        if hermite is not None:
            nodes, masses = roots_hermitenorm(hermite)
            ids = np.indices((hermite,)*r).reshape(r,-1).T
            t = nodes[ids]
            # Tensor weights / N_r(0,I) density, before the affine-map Jacobian.
            correction = np.log(masses[ids]).sum(1)+.5*(t*t).sum(1)
        else:
            s = np.clip(qmc.Sobol(r+1,scramble=True,seed=seed).random_base2(power),1e-14,1-1e-14)
            t = ndtri(s[:,:r])*np.sqrt(DF/chdtri(DF,s[:,r:]))
            tlog = gammaln((DF+r)/2)-gammaln(DF/2)-r/2*np.log(DF*np.pi)
            tlog -= .5*(DF+r)*np.log1p((t*t).sum(-1)/DF)
            correction = -tlog-np.log(len(t))
        self.M = len(t)
        self.batch = max(1,min(80,int(1_000_000/(self.M*d.y.shape[1]))))
        self.u, self.offset = [], []
        for b, w in zip(base,W):
            mode, root, _ = mode_geometry(d,b,w)
            u = mode[:,None,:]+t @ root.swapaxes(-2,-1)
            offset = (np.log(np.diagonal(root,axis1=-2,axis2=-1)).sum(-1)[:,None]
                      -.5*(u*u).sum(-1)-.5*r*np.log(2*np.pi)+correction)
            self.u.append(u)
            self.offset.append(offset)

    def evaluate(self,p,derivative=False,posterior=False):
        d = self.d
        base, WA = predictors(d,p)
        K,n = base.shape[:2]
        logm = np.empty((n,K))
        ess = np.empty((n,K))
        gradients = []
        weights = []
        for k, (u, logw) in enumerate(zip(self.u,self.offset)):
            bd = np.empty((n,d.x.shape[-1]))
            ad = np.empty((n,*p.A.shape[1:]))
            weighted = np.empty((n,self.M)) if posterior else None
            for ix0 in range(0,n,self.batch):
                ix = slice(ix0,ix0+self.batch)
                eta = base[k,ix,None,:]+u[ix] @ WA[k,ix].swapaxes(-2,-1)
                y, mask = d.y[ix,None,:],d.mask[ix,None,:]
                mass = ((sx(eta,y,d)*mask).sum(-1) if self.mass_reducer is None else
                        self.mass_reducer(eta, d.y[ix], d.mask[ix]))
                vals = mass+logw[ix]
                z = logsumexp(vals,axis=1)
                logm[ix,k] = z
                w = np.exp(vals-z[:,None])
                ess[ix,k] = 1/(w*w).sum(1)
                if posterior:
                    weighted[ix] = w
                if derivative:
                    residual = score(d,eta,y)*mask*w[...,None]
                    bd[ix] = (residual.sum(1)[:,None,:] @ d.x[ix])[:,0]
                    ad[ix] = d.z[ix].swapaxes(-2,-1) @ (residual.swapaxes(-2,-1) @ u[ix])
            if derivative:
                gradients.append((bd,ad))
            if posterior:
                weights.append(weighted)
        joints = logm+np.log(p.pi)
        marginal = logsumexp(joints,axis=1)
        tau = np.exp(joints-marginal[:,None])
        out = dict(ll=float((marginal+constants(d)).sum()), ess=ess, tau=tau)
        if derivative:
            g = np.array([(bd*tau[:,k,None]).sum(0) for k,(bd,ad) in enumerate(gradients)])
            h = np.array([(ad*tau[:,k,None,None]).sum(0) for k,(bd,ad) in enumerate(gradients)])
            out.update(beta=g,A=h,logits=tau.sum(0)-n*p.pi)
        if posterior:
            out["weights"] = [w*tau[:,k,None] for k,w in enumerate(weights)]
        return out


def residuals(d,p,ev):
    gram = p.A.swapaxes(1,2) @ p.A
    eig, basis = np.linalg.eigh(gram)
    cross = p.A.swapaxes(1,2) @ ev["A"]
    skew = cross-cross.swapaxes(1,2)
    coordinate = basis.swapaxes(1,2) @ skew @ basis
    denom = eig[:,:,None]+eig[:,None,:]
    omega = basis @ np.divide(coordinate,denom,out=np.zeros_like(coordinate),
                              where=denom>1e-12) @ basis.swapaxes(1,2)
    horizontal = ev["A"]-p.A@omega
    return dict(legacy=float(max(abs(ev["logits"]).max()/d.n,
                                 abs(ev["beta"]).max()/d.mask.sum(),
                                 abs(ev["A"]).max()/d.mask.sum())),
                invariant=float(max(abs(ev["logits"]).max()/d.n,
                                    np.linalg.norm(ev["beta"],axis=1).max()/d.mask.sum(),
                                    np.linalg.norm(ev["A"],axis=(1,2)).max()/d.mask.sum())),
                horizontal_per_visit=float(np.linalg.norm(horizontal,axis=(1,2)).max()/
                                           d.mask.sum()),
                rotation=float(np.linalg.norm(skew)),
                min_loading_sv=float(np.linalg.svd(p.A,compute_uv=False).min()),
                min_pi=float(p.pi.min()))


class Chart:
    """Local lower-triangular loading gauge based on pivoted QR of each loading."""
    def __init__(self,p):
        self.K,self.q,self.r = p.A.shape
        self.p = p.beta.shape[1]
        self.mask = np.ones(p.A.shape,dtype=bool)
        a = p.A.copy()
        i,j = np.triu_indices(self.r,1)
        for k,M in enumerate(a):
            piv = qr(M.T,mode="economic",pivoting=True)[2][:self.r]
            R,T = np.linalg.qr(M[piv].T)
            signs = np.where(T.diagonal()>=0,1.,-1.)
            a[k] = M @ (R*signs)
            self.mask[k,piv[i],j] = False
            a[k,~self.mask[k]] = 0.
        self.initial = self.pack(np.log(p.pi[:-1]/p.pi[-1]),p.beta,a)

    def pack(self,l,b,a):
        return np.r_[l,b.ravel(),a[self.mask]]

    def decode(self,v):
        K = self.K
        l = np.r_[v[:K-1],0.]
        A = np.zeros(self.mask.shape)
        stop = K-1+K*self.p
        A[self.mask] = v[stop:]
        return Params(np.exp(l-logsumexp(l)),v[K-1:stop].reshape(K,self.p),A)

    def grad(self,result):
        return self.pack(result["logits"][:-1],result["beta"],result["A"])


def fit_reference(d,p,stages,seed,log=lambda row:None):
    clock = perf_counter()
    history = []
    for stage,(power,maxiter) in enumerate(stages):
        chart = Chart(p)
        rule = Rule(d,chart.decode(chart.initial),power,seed+stage)
        def objective(v):
            est = chart.decode(v)
            res = rule.evaluate(est,derivative=True)
            return -res["ll"]/d.n,-chart.grad(res)/d.n
        x = chart.initial
        if not stage:
            val,g = objective(x)
            rng = np.random.default_rng(seed)
            errs = []
            for _ in range(3):
                direction = rng.normal(size=len(x))
                direction /= np.linalg.norm(direction)
                h = 2e-5
                fd = (objective(x+h*direction)[0]-objective(x-h*direction)[0])/(2*h)
                errs.append(float(abs(fd-g@direction)))
            assert max(errs)<1e-7, errs
            log(dict(gradient_check=errs, stage=stage))
        def record(x):
            f,g = objective(x)
            row = dict(stage=stage,iteration=len(history)+1,frozen_ll=float(-f*d.n),
                       chart_score=float(abs(g).max()),elapsed=perf_counter()-clock)
            history.append(row)
            log(row)
        ans = minimize(objective,x,method="L-BFGS-B",jac=True,callback=record,
                       options=dict(maxiter=maxiter,gtol=2e-5,ftol=2e-11,maxls=35))
        p = chart.decode(ans.x)
        log(dict(stage=stage, stop=str(ans.message), nfev=int(ans.nfev)))
    return p,history


def m_step(d,old,points,weights,steps,px=False, tol=2e-6,weighted_reducer=None):
    """Weighted GLM M-step, followed by the independent expanded covariance CM-step."""
    K,q,r = old.A.shape
    p = old.beta.shape[-1]
    mass = np.array([w.sum() for w in weights])
    out = Params(mass/mass.sum(),old.beta.copy(),old.A.copy())
    psi = np.tile(np.eye(r),(K,1,1))
    errors, gain, iterations, psi_eig = [], [], [], []
    for k,(u,w) in enumerate(zip(points,weights)):
        scale = d.mask.sum()*w.sum()/d.n
        def objective(a):
            # Process batches without materializing a dense design in u ⊗ Z.
            g = np.zeros_like(a)
            value = 0.
            batch = min(d.n,max(1,int(1_000_000/(u.shape[1]*d.y.shape[1]))))
            for i in range(0,d.n,batch):
                ix = slice(i,i+batch)
                ds = d.take(ix)
                beta,A = a[:p],a[p:].reshape(q,r)
                e = (ds.x@beta)[:,None,:]+u[ix]@(ds.z@A).swapaxes(-2,-1)
                y, mask = ds.y[:,None,:],ds.mask[:,None,:]
                if weighted_reducer is None or d.family!="binary":
                    weight = w[ix,:,None]*mask
                    value += np.sum(sx(e,y,ds)*weight)
                    err = score(ds,e,y)*weight
                else:
                    value += weighted_reducer(e,ds.y,ds.mask,w[ix])
                    err = e
                ga = (ds.z.swapaxes(-2,-1) @ (err.swapaxes(-2,-1) @ u[ix])).sum(0)
                gb = np.einsum("it,itp->p",err.sum(1),ds.x)
                g += np.r_[gb,ga.ravel()]
            return -value/scale,-g/scale

        a = np.r_[old.beta[k],old.A[k].ravel()]
        previous_value,previous_grad = objective(a)
        cache = dict(x=a.copy(),value=previous_value,grad=previous_grad)
        def cached(x):
            if not np.array_equal(x,cache["x"]):
                value,grad = objective(x)
                cache.update(x=x.copy(),value=value,grad=grad)
            return cache["value"],cache["grad"]
        before = previous_value
        result = minimize(cached,a,method="L-BFGS-B",jac=True,
                          options=dict(maxiter=steps,gtol=tol/3,ftol=3e-14))
        best = result.x if result.fun<=before else a
        final, g = cached(best)
        errors.append(float(abs(g).max()))
        gain.append(float((before-final)*scale))
        iterations.append(int(result.nit))
        out.beta[k],out.A[k] = best[:p],best[p:].reshape(q,r)
        if px:
            psi[k] = np.einsum("im,imj,iml->jl",w,u,u,optimize=True)/mass[k]
        psi_eig.append(np.linalg.eigvalsh(psi[k]).tolist())
    return out,psi,dict(residual=float(max(errors)),class_residuals=errors,
                        fit_iterations=iterations,glm_gain=sum(gain),psi_eig=psi_eig)


def reduce(p,psi):
    return Params(p.pi,p.beta,p.A @ np.linalg.cholesky(psi))


def audit(d,p,powers,seed):
    out = []
    for i,power in enumerate(powers):
        v = Rule(d,p,power,seed+i).evaluate(p,derivative=True)
        out.append(dict(power=power,seed=seed+i,ll=v["ll"],
                        min_ess=float(v["ess"].min()),**residuals(d,p,v)))
    return out


def moving_reference(d,p,stages,log,mass_reducer=None):
    """Refresh adaptive GH nodes every evaluation and audit Fisher-score accuracy."""
    clock = perf_counter()
    history = []
    for stage,(order,limit) in enumerate(stages):
        chart = Chart(p)
        last = {}
        def objective(v):
            if "x" in last and np.array_equal(v,last["x"]):
                return last["f"],last["g"]
            est = chart.decode(v)
            if est.pi.min()<1e-15:
                return 1e100,np.zeros_like(v)
            e = Rule(d,est,0,0,hermite=order,mass_reducer=mass_reducer).evaluate(est,derivative=True)
            f,g = -e["ll"]/d.n,-chart.grad(e)/d.n
            last.update(x=v.copy(),f=f,g=g,stats=residuals(d,est,e))
            return f,g

        def record(v):
            f,g = objective(v)
            row = dict(stage=stage,order=order,iteration=len(history)+1,
                       ll=float(-f*d.n),chart_score=float(abs(g).max()),
                       elapsed=perf_counter()-clock,**last["stats"])
            history.append(row)
            log(row)
        ans = minimize(objective,chart.initial,method="L-BFGS-B",jac=True,callback=record,
                       options=dict(maxiter=limit,gtol=8e-5,ftol=1e-12,maxls=24))
        p = chart.decode(ans.x)
        log(dict(stage=stage,order=order,stop=str(ans.message),nfev=int(ans.nfev)))
        _,g = objective(ans.x)
        errs = []
        for j in (0,1):
            rng = np.random.default_rng(881+j)
            direction = rng.normal(size=len(g))
            direction /= np.linalg.norm(direction)
            h = 1e-4
            fd = (objective(ans.x+h*direction)[0]-objective(ans.x-h*direction)[0])/(2*h)
            errs.append(float(abs(fd-g@direction)))
        log(dict(stage=stage,order=order,moving_gradient_error=errs))
    return p,history
