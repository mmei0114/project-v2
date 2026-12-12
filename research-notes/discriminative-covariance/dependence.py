"""Score visit-level Bernoulli dependence with one- and two-dimensional quadrature."""
from functools import lru_cache

import numpy as np
from scipy.special import expit, roots_hermitenorm


@lru_cache(maxsize=8)
def gaussian_rule(order):
    x,w=roots_hermitenorm(order)
    return x,w/np.sqrt(2*np.pi)


def binary_moments(mean,cov,order):
    i,j=np.tril_indices(len(mean),-1)
    x,w=gaussian_rule(order)
    var=np.maximum(cov.diagonal(),0.)
    marg=expit(mean[:,None]+np.sqrt(var[:,None])*x)@w
    # The first coordinate's Cholesky pivot may be zero for singular fitted covariance.
    cross=np.divide(cov[i,j],np.sqrt(var[i]),out=np.zeros(len(i)),where=var[i]>1e-15)
    cond=np.sqrt(np.maximum(var[j]-cross**2,0.))
    v=expit(mean[j,None,None]+cross[:,None,None]*x[None,:,None]+cond[:,None,None]*x[None,None,:])@w
    joint=np.einsum("ib,ib,b->i",expit(mean[i,None]+np.sqrt(var[i,None])*x),v,w)
    correlation=joint-marg[i]*marg[j]
    return marg, correlation


def moments(X,Z,beta,D,order):
    rows=[binary_moments(X@b,Z@dk@Z.T,order) for b,dk in zip(beta,D)]
    return tuple(np.stack([x[j] for x in rows]) for j in range(2))


def score(X,Z,truth,beta,D):
    par=(beta,D)
    ref=(truth.beta,truth.D)
    a,b=moments(X,Z,*par,64)
    aa,bb=moments(X,Z,*ref,64)
    x,y=moments(X,Z,*par,48)
    xx,yy=moments(X,Z,*ref,48)
    gh_error=max(np.max(abs(a-x)),np.max(abs(b-y)),np.max(abs(aa-xx)),np.max(abs(bb-yy)))
    var,var_ref=a*(1-a),aa*(1-aa)
    return dict(response_mean_rmse=float(np.sqrt(np.mean((a-aa)**2))),
                response_variance_rmse=float(np.sqrt(np.mean((var-var_ref)**2))),
                response_offdiag_rmse=float(np.sqrt(np.mean((b-bb)**2))),
                max_moment_quadrature_difference=float(gh_error))
