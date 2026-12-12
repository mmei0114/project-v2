"""Training-only proxy contrast and an identifiable common/specific chart."""
import numpy as np
from scipy.linalg import qr
from scipy.special import logsumexp

from convergence_reference import Rule
from guarded_numerics import binary_mass
from joint_information import louis
from model import Params, curvature, mode_geometry, loadings
from shared_subspace import full_loading_chart


def sym(x):
    return (x+x.swapaxes(-2,-1))/2


def clip_psd(x,floor):
    eigen,v=np.linalg.eigh(sym(x))
    return (v*np.maximum(eigen,floor)[...,None,:])@v.swapaxes(-2,-1)


def top(x,r):
    return np.linalg.eigh(sym(x))[1][:,-r:]


def weighted_cov(x,w):
    mean=w.T@x/w.sum(0)[:,None]
    half=x[:,None,:]-mean
    return np.einsum("ik,ikq,ikp->kqp",w,half,half,optimize=True)/w.sum(0)[:,None,None]


def contrast_matrices(D,pi,floor_fraction):
    pooled=np.einsum("k,kij->ij",pi,D)
    delta=D-pooled
    raw=np.einsum("k,kij->ij",pi,delta@delta)
    eig,v=np.linalg.eigh(pooled)
    floor=max(1e-8,floor_fraction*eig.mean())
    W=(v/np.sqrt(np.maximum(eig,floor)))@v.T
    relative=W@delta@W
    transformed=np.einsum("k,kij->ij",pi,relative@relative)
    return pooled,raw,transformed,W,floor


def starts(d,p,cfg):
    """Use only trajectories and responsibilities from an ordinary cold start."""
    r0=cfg["dimensions"]["r0"]
    rank=p.A.shape[-1]
    q=d.q
    tau=Rule(d,p,0,0,hermite=cfg["initial_hermite_order"],mass_reducer=binary_mass).evaluate(p)["tau"]
    w=d.x*.72
    u,root,eta=mode_geometry(d,np.zeros_like(d.y),w)
    x=(.72*u)[:,:q]
    Hinv=root@root.swapaxes(-2,-1)/1.15
    precision=w.swapaxes(-2,-1)@(w*(curvature(d,eta,d.y)*d.mask)[...,None])
    noise=((.72**2)*(Hinv@precision@Hinv))[:,:q,:q]
    uncorrected=weighted_cov(x,tau)
    correction=np.einsum("ik,iab->kab",tau,noise,optimize=True)/tau.sum(0)[:,None,None]
    pi=tau.mean(0)
    floor=cfg["proxy_floor_fraction"]*float(np.einsum("k,kii->",pi,uncorrected))/q
    D=clip_psd(uncorrected-correction,floor)
    pooled,raw,relative,W,white_floor=contrast_matrices(D,pi,cfg["whitening_floor_fraction"])
    V=np.linalg.qr(W@top(relative,rank),mode="reduced")[0]
    U=top(raw,rank)
    B=Params(p.pi,p.beta,V@loadings(V.T@D@V,rank))
    base,E=np.linalg.eigh(pooled)
    common=E[:,-r0:]*np.sqrt(cfg["common_loading_variance_fraction"]*base[-r0:])
    complement=E[:,:-r0]
    resid=complement.T@D@complement
    Aplain=complement@loadings(resid,rank-r0)
    pooled_resid,_,rel_resid,Wres,_=contrast_matrices(resid,pi,cfg["whitening_floor_fraction"])
    P=np.linalg.qr(Wres@top(rel_resid,cfg["structured_contrast_pool"]),mode="reduced")[0]
    mix=cfg["structured_relative_weight"]
    # Keep the original residual covariance on the selected plane, with individual spectra.
    Acontrast=complement@loadings((1-mix)*resid+mix*(P@(P.T@resid@P)@P.T),rank-r0)
    both=lambda A:Params(p.pi,p.beta,np.concatenate((np.broadcast_to(common,(len(p.pi),*common.shape)),A),axis=2))
    diag=dict(soft_mass=pi.tolist(), proxy_covariance=D.tolist(), pooled=pooled.tolist(),
              average_noise_trace=float(np.einsum("k,kii->",pi,correction)),
              average_uncorrected_trace=float(np.einsum("k,kii->",pi,uncorrected)),
              proxy_eigen_floor=floor,whitening_floor=white_floor,
              raw_eigenvalues=np.linalg.eigvalsh(raw).tolist(),relative_eigenvalues=np.linalg.eigvalsh(relative).tolist(),
              raw_relative_plane_distance=float(np.linalg.norm(V@V.T-U@U.T)/np.sqrt(2*rank)),
              raw_energy_of_raw=float(np.trace(U.T@raw@U)),raw_energy_of_relative=float(np.trace(V.T@raw@V)))
    return dict(B=B,C=both(Aplain),D=both(Acontrast)),diag


def gauge(M):
    r=M.shape[-1]
    piv=qr(M.T,mode="economic",pivoting=True)[2][:r]
    R,T=np.linalg.qr(M[piv].T)
    G=M@(R*np.where(T.diagonal()>=0,1.,-1.))
    i,j=np.triu_indices(r,1)
    mask=np.ones_like(G,dtype=bool)
    mask[piv[i],j]=False
    G[~mask]=0.
    return G,mask


class CommonChart:
    """Affine gauge with a common first block and unrestricted specific planes."""
    def __init__(self,p,r0):
        self.k,self.q,self.r=p.A.shape
        self.p_dim=p.beta.shape[-1]
        self.r0=r0
        self.cut=self.k-1+p.beta.size
        common,cmask=gauge(p.A[0,:,:r0])
        parts=[gauge(x) for x in p.A[:,:,r0:]]
        specific,mask=map(np.stack,zip(*parts))
        self.cmask,self.mask=cmask,mask
        self.sep=self.cut+int(cmask.sum())
        self.initial=np.r_[np.log(p.pi[:-1]/p.pi[-1]),p.beta.ravel(),common[cmask],specific[mask]]
        self.J=np.zeros((self.cut+p.A.size,len(self.initial)))
        self.J[:self.cut,:self.cut]=np.eye(self.cut)
        for j,(row,a) in enumerate(np.argwhere(cmask),self.cut):
            self.J[self.cut:,j].reshape(p.A.shape)[:,row,a]=1
        for j,(k,row,a) in enumerate(np.argwhere(mask),self.sep):
            self.J[self.cut:,j].reshape(p.A.shape)[k,row,r0+a]=1

    def decode(self,x):
        eta=np.r_[x[:self.k-1],0.]
        A=np.zeros((self.k,self.q,self.r))
        C=np.zeros((self.q,self.r0))
        C[self.cmask]=x[self.cut:self.sep]
        A[:,:,:self.r0]=C
        A[:,:,self.r0:][self.mask]=x[self.sep:]
        return Params(np.exp(eta-logsumexp(eta)),x[self.k-1:self.cut].reshape(self.k,self.p_dim),A)

    def grad(self,ev):
        return self.J.T@np.r_[ev["logits"][:-1],ev["beta"].ravel(),ev["A"].ravel()]

    def information(self,d,rule,x=None):
        p=self.decode(self.initial if x is None else x)
        ll,g,complete,missing=louis(d,p,full_loading_chart(p),rule)
        return ll,self.J.T@g,self.J.T@complete@self.J,self.J.T@missing@self.J


def geometry(p,cfg):
    r0=cfg["dimensions"]["r0"]
    q=p.A.shape[1]
    C=p.A[0,:,:r0]
    common_error=float(np.max(np.abs(p.A[:,:,:r0]-C)))
    sv=np.linalg.svd(p.A,compute_uv=False)
    Q=np.linalg.qr(p.A,mode="reduced")[0]
    average=np.eye(q)-(Q@Q.swapaxes(-2,-1)).mean(0)
    e=np.linalg.eigvalsh(average)
    # A regular tuple has exactly r0 shared range directions, separated from the remaining spectrum.
    valid=(p.pi.min()>cfg["label_probability_min"] and sv[:,-1].min()>1e-6 and
           common_error<1e-12 and np.linalg.svd(C,compute_uv=False)[-1]>1e-6 and e[r0]>cfg["geometry_min_gap"])
    return dict(valid=bool(valid),common_error=common_error,min_class_singular=float(sv[:,-1].min()),
                intersection_gap=float(e[r0]),intersection_eigenvalues=e.tolist(),
                max_nonorthogonality=float(np.linalg.norm(C.T@p.A[:,:,r0:],axis=(1,2)).max()))
