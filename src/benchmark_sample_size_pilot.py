"""Measure precision-preserving kernels without changing the frozen pilot estimator."""
from concurrent.futures import ThreadPoolExecutor
from statistics import median
from threading import Event, Thread
from time import perf_counter, process_time
import argparse
import json
from subprocess import Popen, check_output
import sys

import numpy as np
from scipy.special import roots_hermitenorm
from threadpoolctl import threadpool_limits

from adaptive_mcem import fitted
from convergence_reference import Rule
from guarded_numerics import binary_mass
from guarded_validation import Precision
from model import mode_geometry, predictors, simulate
from sample_size_pilot import ROOT, read_pilot, rss_peak
from study import atomic_json
from validate_fixed_endpoint import BASE_CONFIG, read

SINGLE = {"baseline": "Frozen batch", "small": "Half-size subject batches",
          "large": "Double-size subject batches", "numpy": "Vectorized NumPy Bernoulli",
          "stream": "Stream latent nodes by subject batch", "cache_manifest": "Exact-key cached likelihood"}


def inputs(rep=1):
    case = ROOT/"n1000"/f"rep-{rep:02d}"
    c = read(case/"config.json")
    settings = {k:v for k,v in c["settings"].items() if k not in ("p","K","r")}
    d, _, _ = simulate(c["seeds"]["data"],**settings)
    p = fitted(read(case/"checkpoint-fit.json")["p"])
    return d,p


def vectorized(eta, y, mask):
    sign = 1. - 2. * y[:, None, :]
    return (-np.logaddexp(0., sign * eta) * mask[:, None, :]).sum(-1)


class BatchedNodes:
    """Same affine node transform and correction, evaluated only on the active slice."""
    def __init__(self, t, correction, mode, root):
        self.t, self.correction, self.mode, self.root = t, correction, mode, root
        self.logdet = np.log(np.diagonal(root, axis1=-2, axis2=-1)).sum(-1)
        self.nodes = None

    def pair(self, ix):
        if self.nodes is None or self.nodes[0] != ix:
            u = self.mode[ix, None, :] + self.t @ self.root[ix].swapaxes(-2, -1)
            offset = (self.logdet[ix, None] - .5 * (u*u).sum(-1)
                      - .5 * self.t.shape[-1] * np.log(2*np.pi) + self.correction)
            self.nodes = ix,u,offset
        return self.nodes[1:]


class NodeView:
    def __init__(self, nodes, index):
        self.nodes, self.index = nodes, index

    def __getitem__(self, ix):
        return self.nodes.pair(ix)[self.index]


def stream_rule(d,p,order):
    """Build compact metadata and let the frozen evaluator consume lazy slices."""
    nodes, masses = roots_hermitenorm(order)
    ids = np.indices((order,) * p.A.shape[-1]).reshape(p.A.shape[-1],-1).T
    t = nodes[ids]
    correction = np.log(masses[ids]).sum(1)+.5*(t*t).sum(1)
    rule = Rule.__new__(Rule)
    rule.d, rule.mass_reducer = d, binary_mass
    rule.M = len(t)
    rule.batch = max(1,min(80,int(1_000_000/(rule.M*d.y.shape[1]))))
    rule.u, rule.offset = [], []
    bases, weights = predictors(d,p)
    for base, weight in zip(bases,weights):
        mode, root, _ = mode_geometry(d,base,weight)
        source = BatchedNodes(t,correction,mode,root)
        rule.u.append(NodeView(source,0))
        rule.offset.append(NodeView(source,1))
    return rule


def audit_error(result, reference):
    # Tight enough to catch changed nodes, coordinates, and likelihood arithmetic.
    tolerances = dict(ll=5e-10,tau=2e-13,ess=2e-9,beta=2e-10,A=2e-10,logits=2e-10)
    diff = {k:float(np.max(np.abs(result[k]-reference[k]))) for k in tolerances}
    if not all(diff[k]<=tol for k,tol in tolerances.items()):
        raise ArithmeticError(f"Observable outputs differ from frozen quadrature: {diff}")
    return diff


def kernel(variant, reps):
    with threadpool_limits(limits=1):
        d,p = inputs()
        binary_mass(np.zeros((2,10,50)),d.y[:2],d.mask[:2])
        order=9
        reference_file = ROOT/"kernel-reference.npz"
        policy = Precision(d, read(BASE_CONFIG)) if variant == "cache_manifest" else None
        if policy is not None:
            policy.hermite(p,order,True)
        times, cpu_times = [], []
        for _ in range(reps):
            start,cpu = perf_counter(),process_time()
            if policy is not None:
                result = policy.hermite(p,order,True)
            else:
                reducer = vectorized if variant == "numpy" else binary_mass
                rule = stream_rule(d,p,order) if variant == "stream" else Rule(d,p,0,0,hermite=order,mass_reducer=reducer)
                if variant == "small":
                    rule.batch = max(1,rule.batch//2)
                if variant == "large":
                    rule.batch *= 2
                result = rule.evaluate(p,derivative=True)
                del rule
            times.append(perf_counter()-start)
            cpu_times.append(process_time()-cpu)
        if variant=="baseline":
            np.savez(reference_file,**result)
        with np.load(reference_file) as reference:
            diff = audit_error(result,reference)
        return dict(family="GH9 得分及似然", variant=SINGLE[variant], wall_median=median(times),
                    times=times, cpu_times=cpu_times, peak_rss_bytes=rss_peak(), errors=diff,
                    ll_error=diff["ll"],score_error=max(diff[k] for k in ("beta","A","logits")))


def task(reps):
    with threadpool_limits(limits=1):
        values = []
        for rep in reps:
            start,cpu = perf_counter(),process_time()
            d,p = inputs(rep)
            result = Rule(d,p,0,0,hermite=7,mass_reducer=binary_mass).evaluate(p,derivative=True)
            checksum = {k:np.asarray(result[k]).ravel().tolist() for k in ("ll","beta","A","logits")}
            values.append(dict(rep=rep,ll=result["ll"],cpu_seconds=process_time()-cpu,wall_seconds=perf_counter()-start,
                               peak_rss_bytes=rss_peak(),checksum=checksum))
        return values


def parallel(workers, reps):
    import psutil

    stop = Event()
    profile = []
    live = []
    def sample():
        while not stop.is_set():
            resident = 0
            for proc in list(live):
                try:
                    resident += psutil.Process(proc.pid).memory_info().rss
                except (psutil.NoSuchProcess, psutil.AccessDenied, PermissionError):
                    pass
            profile.append(resident)
            stop.wait(.15)
    def work(chunk):
        with Popen([sys.executable,__file__,"--task",*map(str,chunk)],stdout=-1,text=True) as proc:
            live.append(proc)
            try:
                output,_ = proc.communicate()
                if proc.returncode:
                    raise RuntimeError(f"Benchmark worker exited with {proc.returncode}.")
                return json.loads(output)
            finally:
                live.remove(proc)
    started = perf_counter()
    sampler = Thread(target=sample,daemon=True)
    sampler.start()
    try:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            batches = list(pool.map(work,[reps[j::workers] for j in range(workers)]))
        values = [batches[j%workers][j//workers] for j in range(len(reps))]
        elapsed = perf_counter()-started
    finally:
        stop.set()
        sampler.join()
    return dict(workers=workers,elapsed=elapsed,task_cpu_seconds=sum(x["cpu_seconds"] for x in values),
                peak_total_rss_bytes=max(profile),tasks=values)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--kernel",choices=tuple(SINGLE))
    ap.add_argument("--task",nargs="+",type=int,help=argparse.SUPPRESS)
    ap.add_argument("--reps",type=int,default=3)
    args=ap.parse_args()
    if args.kernel:
        print(json.dumps(kernel(args.kernel,args.reps)))
        return
    if args.task:
        print(json.dumps(task(args.task)))
        return
    read_pilot()
    variants = [json.loads(check_output([sys.executable,__file__,"--kernel",name,"--reps",str(args.reps)],text=True))
                for name in SINGLE]
    # Same six evaluations and fixed ordering at each worker count. One batch per count.
    results = [parallel(w,[1,2,3,1,2,3]) for w in (1,2,3)]
    baseline = [x.pop("checksum") for x in results[0]["tasks"]]
    for p in results:
        p["speedup"] = results[0]["elapsed"]/p["elapsed"]
        p["efficiency"] = p["speedup"]/p["workers"]
        if p["workers"] == 1:
            continue
        for original, row in zip(baseline,p["tasks"]):
            other = row.pop("checksum")
            if original != other:
                raise ArithmeticError("Worker count changed a likelihood or score checksum.")
    atomic_json(ROOT/"kernel-benchmark.json",dict(kernels=variants,parallel=results))


if __name__=="__main__":
    main()
