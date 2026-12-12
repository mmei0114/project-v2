"""Quotient coordinates and guarded observed-likelihood Newton for shared PCA."""
from types import SimpleNamespace
from time import perf_counter

import numpy as np
from scipy.optimize import minimize

from convergence_reference import Chart, Rule, cov_change
from joint_information import louis
from model import Params


def full_loading_chart(p):
    return SimpleNamespace(mask=np.ones_like(p.A,dtype=bool))


def frame(loadings, s):
    q = loadings.shape[1]
    if s == q:
        return np.eye(q), np.empty((q,0))
    stacked = loadings.transpose(1,0,2).reshape(q,-1)
    u = np.linalg.svd(stacked,full_matrices=True)[0]
    return u[:,:s], u[:,s:]


def projected(p,s):
    V,_ = frame(p.A,s)
    return Params(p.pi,p.beta,V@(V.T@p.A))


class SharedChart:
    """Local graph of a Grassmann plane, with the existing per-class loading gauge."""
    def __init__(self,p,s):
        self.V,self.W = frame(p.A,s)
        self.inner = Chart(Params(p.pi,p.beta,self.V.T @ p.A))
        self.base = len(self.inner.initial)
        self.shape = (self.W.shape[1],s)
        self.initial = np.r_[self.inner.initial,np.zeros(np.prod(self.shape),dtype=float)]
        self.cut = p.pi.size-1+p.beta.size
        self.A_shape = p.A.shape

    def parts(self,x):
        b = self.inner.decode(x[:self.base])
        return b,self.V+self.W@x[self.base:].reshape(self.shape)

    def decode(self,x):
        b,U = self.parts(x)
        return Params(b.pi,b.beta,U @ b.A)

    def grad(self,x,ev):
        b,U = self.parts(x)
        G = ev["A"]
        return np.r_[self.inner.pack(ev["logits"][:-1],ev["beta"],U.T@G),
                     np.einsum("kij,ksj->is",self.W.T@G,b.A).ravel()]

    def jacobian(self,x):
        b,U = self.parts(x)
        J = np.zeros((self.cut+int(np.prod(self.A_shape)),len(x)))
        J[:self.cut,:self.cut] = np.eye(self.cut)
        mask = self.inner.mask
        for col,(k,i,j) in enumerate(np.argwhere(mask),self.cut):
            J[self.cut:,col].reshape(self.A_shape)[k,:,j] = U[:,i]
        for col,(i,j) in enumerate(np.ndindex(self.shape),self.base):
            J[self.cut:,col].reshape(self.A_shape)[:] = self.W[:,i][None,:,None]*b.A[:,j,None,:]
        return J

    def second_term(self,g):
        """Sum g_A d²A/dx² for A=(V+WH)B, with only mixed H/B blocks."""
        block = np.zeros((len(self.initial),len(self.initial)))
        grad_A = g[self.cut:].reshape(self.A_shape)
        for col,(k,s,j) in enumerate(np.argwhere(self.inner.mask),self.cut):
            for row,i in enumerate(range(self.shape[0])):
                idx = self.base+row*self.shape[1]+s
                block[col,idx] = block[idx,col] = self.W[:,i]@grad_A[k,:,j]
        return block

    def factors(self,x):
        b,U = self.parts(x)
        V,T = np.linalg.qr(U,mode="reduced")
        return V,T@b.A


def dimensions(s,q,r,K,p_dim):
    return int((q-s)*s+K*(s*r-r*(r-1)//2)+K*p_dim+K-1)


def rule(d,p,policy,order):
    return Rule(d,p,0,0,hermite=order,mass_reducer=policy.mass)


def information(d,chart,policy,order):
    x = chart.initial
    p = chart.decode(x)
    ll,g,complete,missing = louis(d,p,full_loading_chart(p),rule(d,p,policy,order))
    J = chart.jacobian(x)
    complete = J.T@complete@J
    observed = complete-J.T@missing@J-chart.second_term(g)
    return ll,J.T@g,complete,(observed+observed.T)/2


def regular(p,s,cfg):
    values = np.linalg.svd(p.A,compute_uv=False)
    pooled = np.linalg.svd(p.A.transpose(1,0,2).reshape(p.A.shape[1],-1),compute_uv=False)
    return dict(min_pi=float(p.pi.min()), individual_ratio=float((values[:,-1]/values[:,0]).min()),
                pooled_ratio=float(pooled[s-1]/pooled[0]), pooled_tail=float(np.linalg.norm(pooled[s:])/pooled[0]),
                feasible=bool(p.pi.min()>cfg["lambda_min_mix"] and
                    values[:,-1].min()>1e-8 and pooled[s-1]>1e-8 and
                    (values[:,-1]/values[:,0]).min()>cfg["rank_min_ratio"] and
                    pooled[s-1]/pooled[0]>cfg["rank_min_ratio"]))


def normalized(g,complete,observed):
    scale = np.sqrt(np.maximum(complete.diagonal(),1e-12))
    return g/scale,observed/scale[:,None]/scale[None,:],scale


def optimize(d,p,s,policy,cfg,seed,log):
    start=perf_counter()
    accepted=[]
    status="update budget exhausted"
    for it in range(cfg["max_updates"]):
        if perf_counter()-start>=cfg["soft_seconds"]:
            status="wall-clock budget exhausted"
            break
        chart=SharedChart(p,s)
        x=chart.initial
        origin=chart.decode(x)
        found=False
        for order in cfg["rule_orders"]:
            ll,g,C,I = information(d,chart,policy,order)
            gscaled,H,scale = normalized(g,C,I)
            eig,S = np.linalg.eigh(H)
            quadratic = .5*np.dot((S.T@gscaled)**2,1/eig) if eig[0]>0 else None
            log(dict(kind="direction",i=it,order=order,quadratic=quadratic,
                     score=float(abs(gscaled).max()),lambda_min=float(eig[0]),elapsed=perf_counter()-start))
            if (order==cfg["rule_orders"][-1] and quadratic is not None and
                quadratic<cfg["local_quadratic_gain_max_nats"]*.30 and
                abs(gscaled).max()<cfg["scaled_score_max"]*.75):
                status="stationarity screen"
                break
            floor=max(cfg["absolute_eigen_floor"],cfg["relative_eigen_floor"]*eig[-1])
            step=(S@((S.T@gscaled)/np.maximum(eig,floor)))/scale
            step *= min(1.,cfg["proposal_radius"]/max(np.linalg.norm(step),1e-12))
            slope=float(g@step)
            for j in range(cfg["max_backtracks"]):
                if perf_counter()-start>=cfg["soft_seconds"]:
                    break
                t=2.**-j
                candidate=chart.decode(x+t*step)
                feasible=regular(candidate,s,cfg)["feasible"]
                gain=(policy.hermite(candidate,7)["ll"]-policy.hermite(origin,7)["ll"]) if feasible else None
                checks=(policy.check(d,origin,candidate,seed+601*it+37*j+10001*order)
                        if gain is not None and gain>max(0.,1e-4*t*slope) else [])
                found=bool(checks and checks[-1]["accepted"])
                log(dict(kind="trial",i=it,order=order,backtrack=j,gain=gain,guard=checks,accepted=found,
                         elapsed=perf_counter()-start))
                if found:
                    V0,_=frame(origin.A,s)
                    V1,B1=chart.factors(x+t*step)
                    move=dict(kind="accepted",i=it,order=order,gain=gain,cov_change=cov_change(origin,candidate),
                              projector_change=float(np.linalg.norm(V1@V1.T-V0@V0.T)),
                              elapsed=perf_counter()-start)
                    accepted.append(move)
                    log(move,candidate,V1,B1)
                    p=candidate
                    break
                if checks and gain<.015:
                    break
            if found or perf_counter()-start>=cfg["soft_seconds"]:
                break
        if not found:
            if status!="stationarity screen":
                status="wall-clock budget exhausted" if perf_counter()-start>=cfg["soft_seconds"] else "observed ascent unresolved"
            break
    return p,dict(status=status,seconds=perf_counter()-start,accepted=accepted)


def reference(d,p,s,policy,cfg,log):
    """Separate constrained L-BFGS likelihood reference, with newly adapted nodes."""
    started=perf_counter()
    for order,limit in cfg["reference_stages"]:
        chart=SharedChart(p,s)
        count=0
        def objective(x):
            candidate=chart.decode(x)
            ev=rule(d,candidate,policy,order).evaluate(candidate,True)
            return -ev["ll"]/d.n,-chart.grad(x,ev)/d.n
        def trace(x):
            nonlocal count
            count+=1
            log(dict(kind="reference_iterate",order=order,iteration=count,elapsed=perf_counter()-started))
        fit=minimize(objective,chart.initial,jac=True,method="L-BFGS-B",callback=trace,
                     options=dict(maxiter=limit,gtol=8e-5,ftol=1e-12,maxls=15))
        candidate=chart.decode(fit.x)
        log(dict(kind="reference_stop",order=order,nfev=int(fit.nfev),status=str(fit.message),
                 elapsed=perf_counter()-started))
        if regular(candidate,s,cfg)["feasible"]:
            p=candidate
    return p,perf_counter()-started
