"""Paired Period-3 data reconstruction and the twelve frozen interventions."""
from dataclasses import replace
import numpy as np
from scipy.special import expit
from scipy.stats import poisson, nbinom

from common import HERE, MAIN, CONF, load, read, source
from model import Data, Params, loadings

prior=load("period3_oracles",HERE.parent/"toeplitz-pattern-comparison/run.py")
dense,easy=prior.dense,prior.easy
ORACLE,PILOT,CAL,FIT=prior.settings()
AUDIT=read(MAIN/"truth/design.json")
TRUTH=Params(*(np.asarray(AUDIT["truth"][k]) for k in ("pi","beta","A")))
X,TIME=np.asarray(AUDIT["X"]),np.asarray(AUDIT["visit_time"])
Z=X[:,:TRUTH.A.shape[1]]


def random_stream(seed,n,truth=TRUTH):
    return easy.prior.rng_pair(seed,truth,n,len(TIME),Z.shape[1])


def simulate(seed,n,truth=TRUTH,family="binary"):
    labels,normal,u=random_stream(seed,n,truth)
    b=(truth.A[labels]@normal[...,None])[...,0]
    eta=truth.beta[labels]@X.T+b@Z.T
    if family=="binary":
        y=u<expit(eta)
    elif family=="poisson":
        y=poisson.ppf(u,np.exp(eta))
    else:
        y=nbinom.ppf(u,3,expit(np.log(3.)-eta))
    y=np.asarray(y,float)
    if not np.isfinite(y).all() or (y<0).any():
        raise ValueError("Invalid counts in the frozen, untruncated process.")
    return y,labels,b


def from_archive(rep):
    seeds=read(source(rep)/"seeds.json")
    pairs={}
    with np.load(source(rep)/"predictions.npz") as f:
        for split,seed in (("train","data_seed"),("test","test_seed")):
            y,k,b=(f[f"{split}_{name}"] for name in ("response","y","b"))
            simulated=simulate(seeds[seed],len(y))
            np.testing.assert_array_equal(simulated[0],y)
            np.testing.assert_array_equal(simulated[1],k)
            np.testing.assert_allclose(simulated[2],b,atol=2e-13,rtol=0)
            pairs[split]=(y,k,b)
    return pairs,seeds


def count_offset():
    v=np.einsum("ti,kij,tj->kt",Z,TRUTH.D,Z)
    raw=np.sum(TRUTH.pi[:,None]*np.exp(TRUTH.beta@X.T+.5*v))/len(X)
    target=read(CONF)["count_mean"]
    return float(np.log(target/raw))


def paired(job):
    tag=job["tag"] if job["module"]=="sensitivity" else ""
    records, original=from_archive(job["rep"])
    par,family=TRUTH,"binary"
    seed=job["seeds"]
    if tag=="gamma05":
        center=(TRUTH.beta[0]+TRUTH.beta[2])/2
        par=replace(TRUTH,beta=center+(TRUTH.beta-center)/3)
    if tag in ("variance05","variance2"):
        par=replace(TRUTH,A=TRUTH.A*np.sqrt(.5 if tag=="variance05" else 2.))
    if tag in ("poisson","nb"):
        beta=TRUTH.beta.copy()
        beta[:,Z.shape[1]]+=count_offset()
        par,family=replace(TRUTH,beta=beta),tag
    if par is not TRUTH:
        for s,key in (("train","data_seed"),("test","test_seed")):
            records[s]=simulate(original[key],len(records[s][0]),par,family)
    if tag=="n200":
        i=np.sort(np.random.default_rng(seed["subset"]).choice(400,200,replace=False))
        records["train"]=tuple(a[i] for a in records["train"])
    if tag=="n800":
        extra=simulate(seed["synthetic"],400)
        records["train"]=tuple(np.concatenate((a,b)) for a,b in zip(records["train"],extra))
    selected=np.arange(0,50,2) if tag=="T25" else np.arange(50)
    data={}
    for split,(y,k,b) in records.items():
        n=len(y)
        mask=np.ones((n,len(selected)),dtype=bool)
        if tag=="irregular":
            rng=np.random.default_rng(seed[split])
            lengths=rng.integers(20,31,n)
            mask=rng.random((n,50)).argsort(axis=1).argsort(axis=1)<lengths[:,None]
        t=np.broadcast_to(TIME[selected],mask.shape)
        x=np.broadcast_to(X[selected],(*mask.shape,X.shape[1]))
        data[split]=(Data(x,y[:,selected]*mask,mask,t,Z.shape[1],family),k,b)
    target=replace(par,A=loadings(par.D,4))
    return data,par,target
