"""Fisher scores and Louis information in an identifiable loading chart."""
import numpy as np

from convergence_reference import Rule
from model import curvature, score


def louis(d, p, chart, rule):
    """Differentiate the integrated likelihood using posterior moment identities."""
    evaluation = rule.evaluate(p, posterior=True)
    tau = evaluation["tau"]
    K, p_dim = p.beta.shape
    mixing_dim = K - 1
    r = p.A.shape[-1]
    outcome_dim = mixing_dim + K*p_dim + int(chart.mask.sum())
    complete = np.zeros((outcome_dim, outcome_dim))
    second = np.zeros_like(complete)
    mean = np.zeros((d.n, outcome_dim))
    mean[:, :mixing_dim] = tau[:, :-1]
    second[:mixing_dim, :mixing_dim] = np.diag(tau[:, :-1].sum(0))
    pi = p.pi[:-1]
    complete[:mixing_dim, :mixing_dim] = d.n*(np.diag(pi)-np.outer(pi,pi))
    first_loading = mixing_dim + K*p_dim
    for k, (nodes, weights) in enumerate(zip(rule.u, evaluation["weights"])):
        keep = chart.mask[k].ravel()
        width = int(keep.sum())
        indices = np.r_[mixing_dim+k*p_dim+np.arange(p_dim), first_loading+np.arange(width)]
        first_loading += width
        information = np.zeros((p_dim+width,p_dim+width))
        raw_second = np.zeros_like(information)
        for start in range(0,d.n,rule.batch):
            ix = slice(start,start+rule.batch)
            X,Z,U,W = d.x[ix],d.z[ix],nodes[ix],weights[ix]
            eta = (X@p.beta[k])[:,None,:] + U @ (Z@p.A[k]).swapaxes(-2,-1)
            response = d.y[ix,None,:]
            mask = d.mask[ix,None,:]
            error = score(d,eta,response)*mask
            fixed_score = error @ X
            load_score = ((error@Z)[...,None]*U[:,:,None,:]).reshape(*U.shape[:2],-1)[...,keep]
            subject_score = np.concatenate([fixed_score,load_score],axis=-1)
            mean[ix,indices] = np.einsum("im,imd->id",W,subject_score)
            weighted_score = (np.sqrt(W)[...,None]*subject_score).reshape(-1,len(indices))
            raw_second += weighted_score.T @ weighted_score

            v = curvature(d,eta,response)*mask*W[...,None]
            diag = v.sum(1)
            u1 = v.swapaxes(1,2) @ U
            uu = (U[...,None]*U[:,:,None,:]).reshape(*U.shape[:2],r*r)
            u2 = (v.swapaxes(1,2) @ uu).reshape(*diag.shape,r,r)
            bb = np.einsum("itp,it,its->ps",X,diag,X,optimize=True)
            ba = np.einsum("itp,itq,ita->pqa",X,Z,u1,optimize=True).reshape(p_dim,-1)[:,keep]
            aa = np.einsum("itq,its,itab->qasb",Z,Z,u2,optimize=True).reshape(len(keep),len(keep))
            information += np.block([[bb,ba],[ba.T,aa[np.ix_(keep,keep)]]])
        complete[np.ix_(indices,indices)] = information
        second[np.ix_(indices,indices)] = raw_second
        if k < mixing_dim:
            second[k,indices] = second[indices,k] = mean[:,indices].sum(0)
    missing = second - mean.T @ mean
    gradient = mean.sum(0)
    gradient[:mixing_dim] -= d.n*pi
    return evaluation["ll"], gradient, complete, missing


def check_difference(p,chart,rule,g,information,seed):
    """Use frozen quadrature nodes so Louis and finite differences share an objective."""
    rng = np.random.default_rng(seed)
    x = chart.initial
    K = len(p.pi)
    first_loading = K-1 + p.beta.size
    beta, load, mixture = (rng.normal(size=x.size) for _ in range(3))
    beta[:K-1] = beta[first_loading:] = 0.
    load[:first_loading] = 0.
    mixture[K-1:] = 0.
    beta,load,mixture = (v/np.linalg.norm(v) for v in (beta,load,mixture))
    directions = [beta,load,mixture,(beta+load)/np.sqrt(2)]
    error = []
    eps = 2e-5
    for v in directions:
        plus = rule.evaluate(chart.decode(x+eps*v),True)
        minus = rule.evaluate(chart.decode(x-eps*v),True)
        dg = (chart.grad(plus)-chart.grad(minus))/(2*eps)
        error.append(dict(score=float(abs((plus["ll"]-minus["ll"])/(2*eps)-g@v)),
                          hessian_max=float(np.max(abs(dg+information@v)))))
    return dict(directions=error,
                beta_loading_bilinear=float(beta@information@load))


def scaled_information(complete,missing):
    scale = np.sqrt(np.maximum(np.diag(complete),1e-12))
    observed = complete-missing
    normalized = observed/scale[:,None]/scale[None,:]
    return scale,(normalized+normalized.T)/2


def curvature_record(p,complete,missing):
    _, h = scaled_information(complete,missing)
    logits = len(p.pi)-1
    b = slice(logits,logits+p.beta.size)
    a = slice(b.stop,None)
    vals = np.linalg.eigvalsh(h)
    cross = h[b,a]
    reduced = h[a,a]-cross.T @ np.linalg.pinv(h[b,b],rcond=1e-8,hermitian=True) @ cross
    return dict(eigen_min=float(vals[0]),eigen_max=float(vals[-1]),
                negative_eigenvalues=int((vals<0).sum()),
                eigenvalues=vals.tolist(),
                beta_loading_operator=float(np.linalg.norm(cross,2)),
                beta_loading_frobenius=float(np.linalg.norm(cross)),
                loading_min_conditional=float(np.linalg.eigvalsh(h[a,a])[0]),
                loading_min_profiled_beta=float(np.linalg.eigvalsh(reduced)[0]),
                mixing_cross=float(np.linalg.norm(h[:logits,logits:])))
