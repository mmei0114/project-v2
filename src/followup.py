"""Prespecified-index continuations and a diagnostic that isolates joint proposals."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from diagnostics import compare
from mcem import Budget, fit
from model import initialize, loadings, Params, simulate
from study import atomic_json, learned_metrics, oracle_metrics


def read(rep):
    row = json.loads(Path(f"results/runs/main-{rep:02d}-mcem.json").read_text())
    settings = row["settings"].copy()
    K, r = settings.pop("K"), settings.pop("r")
    d, y, truth = simulate(row["seeds"]["data"], **settings)
    m = row["metrics"]
    p = Params(*[np.array(m[k]) for k in ("pi","beta","A")])
    return row, d, y, truth, p, K, r, settings


def continuation(rep):
    path = Path(f"results/continuation-{rep:02d}.json")
    if path.exists():
        return f"{rep}: cached"
    row, d, y, truth, p, _, _, settings = read(rep)
    budget = Budget(iterations=12, draws=24, cap=96, burn=12, steps=4)
    seed = row["seeds"]["mc"]+29001
    elapsed = perf_counter()
    updated, trace = fit(d, p, seed, budget, checkpoints=True)
    elapsed = perf_counter()-elapsed
    test, ty, _ = simulate(row["seeds"]["test"], **dict(settings,n=120))
    out = learned_metrics(d,y,truth,test,ty,updated,row["seeds"]["evaluate"])
    atomic_json(path, dict(replicate=rep, seed=seed, budget=vars(budget), trace=trace,
                          elapsed=elapsed, metrics=out))
    return f"Continuation {rep}: {trace['status']}, {elapsed:.1f}s"


def kernels():
    path = Path("results/kernel-diagnostics.json")
    if path.exists():
        return "Kernel comparisons: cached"
    row, d, _, _, p, K, r, _ = read(0)
    s = row["selected"]
    init = initialize(d,K,r,row["starts"][s]["init_seed"],s)
    # Undo the saved evaluation alignment to retain the original component coordinates.
    p = p.take(np.argsort(row["metrics"]["label_permutation"]))
    banks = [compare(d, init, row["seeds"]["mc"], "initial", isolate_block=True),
             compare(d, p, row["seeds"]["mc"]+100, "final", isolate_block=True)]
    atomic_json(path, banks)
    return "Kernel comparisons: done"


def rank_curve(force=False):
    path = Path("results/oracle-rank-curve.json")
    if path.exists() and not force:
        return "Oracle rank curve: cached"
    cfg = json.loads(Path("configs/study.json").read_text())
    rows = []
    for scenario in ("main","tail"):
        for i in range(cfg["sensitivity_reps"]):
            main, _, _, _, _, _, _, opts = read(i)
            d, label, full = simulate(main["seeds"]["data"], **dict(
                opts, **cfg["scenarios"][scenario]))
            for rank in (2,4,6,8,d.q):
                par = full if rank==d.q else Params(full.pi, full.beta, loadings(full.D,rank))
                result = oracle_metrics(d,label,par,main["seeds"]["evaluate"],
                                        cfg["oracle_power"],False)
                rows.append(dict(scenario=scenario, replicate=i, rank=rank,
                                 retained_variance=float(np.trace(par.D,axis1=-2,axis2=-1).sum()/
                                                         np.trace(full.D,axis1=-2,axis2=-1).sum()),
                                 **result))
    atomic_json(path,rows)
    return "Oracle rank curve: done"


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--jobs", type=int, default=2)
    args = cli.parse_args()
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        work = [pool.submit(continuation, i) for i in range(3)]
        work += [pool.submit(kernels),pool.submit(rank_curve)]
        for future in work:
            print(future.result(), flush=True)
