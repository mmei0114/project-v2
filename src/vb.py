"""Structured variational Bayes with conditionally exact label probabilities."""
from time import perf_counter

import numpy as np
from scipy.linalg import helmert
import torch
from torch.nn.functional import softplus

from model import integrate, mode_geometry, Params, predictors


def variational_fit(d, initial, seed, scale=.65, steps=650):
    torch.set_num_threads(1)
    rng = torch.Generator().manual_seed(seed)
    clip = torch.nn.utils.clip_grad_norm_
    start = perf_counter()
    K, q, r = initial.A.shape
    p = initial.beta.shape[1]
    basis = torch.tensor(helmert(K, full=False).T, dtype=torch.float32)
    width = K-1+K*(p+q*r)

    def parameter(x):
        return torch.nn.Parameter(torch.tensor(x.copy(), dtype=torch.float32))

    loc = parameter(np.r_[basis.numpy().T@np.log(initial.pi), initial.beta.ravel(), initial.A.ravel()])
    logsd = parameter(np.full(width, -3.))
    base, ZA = predictors(d, initial)
    modes = [mode_geometry(d, b, w)[0] for b,w in zip(base, ZA)]
    init_prob = integrate(d, initial, 6, seed)["tau"]
    score_loc = parameter((np.stack(modes, axis=1)*init_prob[...,None]).sum(1))
    score_logsd = parameter(np.full((d.n,r), -.40))
    priors = torch.cat([torch.ones(K-1), torch.ones(K*p)*1.25, torch.ones(K*q*r)*scale])
    x, z, y, mask = [torch.tensor(v.copy(),dtype=torch.float32)
                     for v in (d.x,d.z,d.y,d.mask)]

    def decode(draw):
        logits = draw[...,:K-1]@basis.T
        b = draw[..., K-1:K-1+K*p].reshape(-1,K,p)
        A = draw[:, K-1+K*p:].reshape(-1,K,q,r)
        return logits.log_softmax(-1), b, A

    def joint(draw, u):
        mix, b, A = decode(draw)
        zu = torch.einsum("skqr,sir->skiq",A,u)
        eta = (torch.einsum("itp,skp->skit",x,b)+
               torch.einsum("itq,skiq->skit",z,zu))
        if d.family=="binary":
            ell = -softplus((1-2*y)*eta)
        elif d.family=="poisson":
            ell = y*eta-eta.exp()
        else:
            v = eta-np.log(d.size)
            ell = -y*softplus(-v)-d.size*softplus(v)
        return (ell*mask).sum(-1)+mix[...,None]

    def kl(m, s, prior):
        return (.5*((m/prior)**2+(s.exp()/prior)**2-1)-s+np.log(prior)
                if isinstance(prior, float) else
                .5*((m/prior)**2+(s.exp()/prior)**2-1)-s+prior.log())

    def estimate(samples):
        theta = loc+logsd.exp()*torch.randn((samples,width),generator=rng)
        u = score_loc+score_logsd.exp()*torch.randn((samples,d.n,r),generator=rng)
        out = joint(theta,u)
        lower = out.logsumexp(1).sum(-1).mean()-kl(loc,logsd,priors).sum()-kl(
            score_loc,score_logsd,1.).sum()
        return lower, out

    params = [loc,logsd,score_loc,score_logsd]
    opt = torch.optim.Adam(params, lr=.027)
    trace = []
    for i in range(steps):
        if i == int(.70*steps):
            opt.param_groups[0]["lr"] *= .35
        opt.zero_grad()
        lower, _ = estimate(3)
        (-lower/d.n).backward()
        clip(params, 10.)
        opt.step()
        if i%50 == 0 or i == steps-1:
            with torch.no_grad():
                check, _ = estimate(32)
                trace.append([i+1,float(check)/d.n])

    with torch.no_grad():
        pi, beta, A = decode(loc[None])
        est = Params(pi[0].exp().numpy().astype(float), beta[0].numpy().astype(float),
                     A[0].numpy().astype(float))
        draws = loc+logsd.exp()*torch.randn((2048,width),generator=rng)
        dp, db, da = decode(draws)
        post = [db.numpy(),da.numpy(),dp.exp().numpy()]
        _, logits = estimate(192)
        probs = logits.softmax(1).mean(0).T.numpy()
        ref = integrate(d,est,8,seed+1)
        theta = loc[None].expand(192,-1)
        u = score_loc+score_logsd.exp()*torch.randn((192,d.n,r),generator=rng)
        j = joint(theta,u)
        plugin = j.softmax(1).mean(0).T.numpy()
        # Conditional joint KL at fixed global location, excluding observation constants.
        vb_local = j.logsumexp(1).mean(0)-kl(score_loc,score_logsd,1.).sum(1)
        from scipy.special import logsumexp
        gap = logsumexp(ref["logm"]+np.log(est.pi),axis=1)-vb_local.numpy()
        aux = dict(steps=steps, prior_loading_sd=scale, trace=trace,
                   local_gap_nats=float(gap.mean()),
                   local_membership_mae=float(abs(plugin-ref["tau"]).mean()),
                   local_disagreement=float(np.mean(plugin.argmax(1)!=ref["tau"].argmax(1))),
                   full_rank_prior="iid normal loadings; likelihood rank determined by r",
                   runtime=perf_counter()-start)
    return est, probs, aux, post
