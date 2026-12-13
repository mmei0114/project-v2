"""Fit the repository's original variational estimator once per training panel."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

from backend import HERE, ROOT
from features import preprocess, validate
from panels import SEEDS, sample, parameters
from model import initialize
import numpy as np

PILOT_IDS = range(807, 813)
TEST_IDS = range(301, 331)
STEPS = 650


def fit_original(train, init_seed, fit_seed, start):
    import vb

    if Path(vb.__file__).resolve() != (ROOT / "src/vb.py").resolve():
        raise ImportError("Expected src/vb.py from this checkout")
    validate(train, 400)
    if start == "crossed":
        initial = preprocess(train, init_seed)[0]
    elif start == "default":
        initial = initialize(train, 4, 4, init_seed, mode=0)
    else:
        raise ValueError(start)
    # Unmodified source, original priors, Adam schedule and posterior samples.
    est, _, info, draws = vb.variational_fit(
        train, initial, fit_seed, scale=0.65, steps=STEPS
    )
    trace = np.asarray(info["trace"])
    if not (
        np.isfinite(trace).all()
        and trace[-1, 0] == STEPS
        and trace[-1, 1] >= trace[0, 1]
    ):
        raise ArithmeticError("Failed finite / improving ELBO check")
    return est, info, draws


def fit_and_pool(train, init_seed, fit_seed, start="crossed"):
    """Return the original point fit and its pooled version for the Period-3 design."""
    from repo_pool import partners, pool

    raw, info, _ = fit_original(train, init_seed, fit_seed, start)
    path = HERE / "repo-results" / f"{start}-rule.json"
    rule = json.loads(path.read_text(encoding="utf8"))["best"]
    pooled = pool(
        raw, partners(raw, start), rule["row"], rule["column"], rule["smooth"]
    )
    return raw, pooled, info


def cache_path(folder, start, i):
    return folder / f"{start}-{i:04d}.npz"


def fit_one(task):
    folder, start, i = task
    train, _, _, init_seed = sample(i, parameters())
    seeds = SEEDS[i - 1]
    tic = perf_counter()
    p, info, draws = fit_original(train, init_seed, seeds["fit_seed"], start)
    seconds = perf_counter() - tic
    picks = np.random.default_rng(seeds["test_integration_seed"] + 3903).choice(
        len(draws[0]), 32, replace=False
    )
    # Only keep what is needed to apply deterministic sharing and check predictions.
    with cache_path(folder, start, i).open("xb") as f:
        np.savez_compressed(
            f,
            pi=p.pi,
            beta=p.beta,
            A=p.A,
            seconds=seconds,
            trace=info["trace"],
            db=draws[0][picks],
            da=draws[1][picks],
            dp=draws[2][picks],
            rep=i,
            init_seed=init_seed,
            fit_seed=seeds["fit_seed"],
        )
    return i, round(seconds, 2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--start", choices=["crossed", "default"], default="crossed")
    args = parser.parse_args()
    args.folder.mkdir(parents=True, exist_ok=True)
    ids = [*PILOT_IDS, *TEST_IDS]
    jobs = [(args.folder, args.start, i) for i in ids]
    if any(cache_path(*job).exists() for job in jobs):
        raise FileExistsError("Choose a new output location or another start")
    with ProcessPoolExecutor(args.workers) as pool:
        for i, elapsed in pool.map(fit_one, jobs):
            print(args.start, i, elapsed, flush=True)
