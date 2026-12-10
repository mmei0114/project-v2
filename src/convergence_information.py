"""Directional missing-information diagnostic in identifiable loading directions."""
import json
from pathlib import Path

import numpy as np

from convergence_experiment import OUT, data
from convergence_reference import Rule
from model import Params, curvature, score
from study import atomic_json


def information(d,p,db,da,rule):
    conditional = rule.evaluate(p,posterior=True)
    complete = np.zeros(d.n)
    first = np.zeros(d.n)
    second = np.zeros(d.n)
    for k,(u,w) in enumerate(zip(rule.u,conditional["weights"])):
        for i in range(0,d.n,rule.batch):
            ix = slice(i,i+rule.batch)
            X,Z = d.x[ix],d.z[ix]
            eta = (X@p.beta[k])[:,None,:]+u[ix]@(Z@p.A[k]).swapaxes(-2,-1)
            direction = (X@db[k])[:,None,:]+u[ix]@(Z@da[k]).swapaxes(-2,-1)
            event, mask = d.y[ix,None,:],d.mask[ix,None,:]
            per_score = (score(d,eta,event)*mask*direction).sum(-1)
            per_info = (curvature(d,eta,event)*mask*direction**2).sum(-1)
            first[ix] += (per_score*w[ix]).sum(1)
            second[ix] += (per_score**2*w[ix]).sum(1)
            complete[ix] += (per_info*w[ix]).sum(1)
    missing = np.maximum(second-first**2,0.).sum()
    return float(complete.sum()),float(missing)


def run():
    results = []
    for rep in (0,1):
        row,d,_,_,archived = data(rep,0)
        path = OUT/f"ghref-{rep}-0.json"
        at = "archived selected fit"
        p = archived
        # The declared states are the first archive and the second start-0 reference.
        if rep==1:
            f = json.loads(path.read_text())
            p = Params(*[np.array(f["p"][key]) for key in ("pi","beta","A")])
            at = "reanchored direct fit"
        k = 0
        rng = np.random.default_rng(8522+rep)
        perturb = {}
        beta = np.zeros_like(p.beta)
        beta[k,-1] = 1.
        perturb["fixed harmonic"] = (beta, np.zeros_like(p.A))
        aa = np.zeros_like(p.A)
        aa[k] = p.A[k]/np.linalg.norm(p.A[k])
        perturb["loading scale"] = (np.zeros_like(p.beta), aa)
        Q,_ = np.linalg.qr(p.A[k])
        normals = rng.normal(size=p.A[k].shape)
        direction = normals-Q@(Q.T@normals)
        b = np.zeros_like(p.A)
        b[k] = direction/np.linalg.norm(direction)
        perturb["loading subspace"] = (np.zeros_like(p.beta), b)
        for h in (5,7):
            rule = Rule(d,p,0,0,hermite=h)
            base = rule.evaluate(p)["ll"]
            for name,(db,da) in perturb.items():
                obs,miss = information(d,p,db,da,rule)
                eps = .001
                def obj(t):
                    return rule.evaluate(Params(p.pi,p.beta+t*db,p.A+t*da))["ll"]
                fd = -(obj(eps)+obj(-eps)-2*base)/(eps**2)
                results.append(dict(rep=rep,at=at,order=h,direction=name,I_complete=obs,
                                    I_missing=miss,I_observed=obs-miss,fraction=miss/obs,
                                    difference_error=abs(fd-obs+miss)))
    atomic_json(OUT/"missing-information.json",results)


if __name__=="__main__":
    run()
