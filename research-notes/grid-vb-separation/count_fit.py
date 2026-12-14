"""Frozen repository Poisson VB. Each job fits a single training set."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

from backend import ROOT
from count_panels import TRACE, count_parameters, sample_count
from count_start import crossed
from model import initialize
import numpy as np

REPS = tuple(range(331, 361))
STRESS = (36, 74)
ARMS = {"original": None, "bands": TRACE}
STARTS = ("default", "crossed")


# Main comparison is the final prediction with unmodified VB for each start.
# Full budget sensitivity for the original default and the crossed band arm.
def tasks(long=False):
    return [
        (i, arm, start, 1300 if long else 650)
        for i in STRESS + REPS
        for arm in ARMS
        for start in STARTS
        if not long or (arm, start) in (("original", "default"), ("bands", "crossed"))
    ]


def filename(folder, job):
    return folder / ("%04d-%s-%s-%d.npz" % job)


def fit(train, seeds, start, steps):
    import vb

    if Path(vb.__file__).resolve() != (ROOT / "src/vb.py").resolve():
        raise ImportError("Wrong VB source")
    if train.family != "poisson" or start not in STARTS:
        raise ValueError("Expected Poisson and a specified start")
    init_seed = seeds["init_seed"]
    p = (
        initialize(train, 4, 4, init_seed, mode=0)
        if start == "default"
        else crossed(train, init_seed)
    )
    return vb.variational_fit(train, p, seeds["fit_seed"], scale=0.65, steps=steps)


def run(args):
    folder, job = args
    i, arm, start, steps = job
    path = filename(folder, job)
    (d, _), _, s = sample_count(i, count_parameters(ARMS[arm]))
    tic = perf_counter()
    try:
        p, prob, info, draws = fit(d, s, start, steps)
        duration = perf_counter() - tic
        trace = np.array(info["trace"])
        if (
            not all(
                np.isfinite(x).all() for x in [p.pi, p.beta, p.A, prob, trace, *draws]
            )
            or trace[-1, 0] != steps
        ):
            raise ArithmeticError("Nonfinite or incomplete fit")
        ix = np.random.default_rng(s["test_integration_seed"] + 3903).choice(
            len(draws[0]), 32, replace=False
        )
        result = dict(
            pi=p.pi,
            beta=p.beta,
            A=p.A,
            trace=trace,
            seconds=duration,
            db=draws[0][ix],
            da=draws[1][ix],
            dp=draws[2][ix],
            fit_seed=s["fit_seed"],
            init_seed=s["init_seed"],
            status="ok",
        )
    except (ValueError, ArithmeticError, RuntimeError, np.linalg.LinAlgError) as err:
        result = dict(status=f"{type(err).__name__}: {err}")
    with path.open("xb") as f:
        np.savez_compressed(f, job=json.dumps(job), **result)
    return job, result["status"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--long", action="store_true")
    args = parser.parse_args()
    args.folder.mkdir(exist_ok=True, parents=True)
    jobs = tasks(args.long)
    if any(filename(args.folder, j).exists() for j in jobs):
        raise FileExistsError("Use a fresh output directory")
    with ProcessPoolExecutor(args.workers) as pool:
        for n, (job, status) in enumerate(
            pool.map(run, [(args.folder, j) for j in jobs]), 1
        ):
            if n % 8 == 0 or status != "ok" or n == len(jobs):
                print(n, len(jobs), job, status, flush=True)
