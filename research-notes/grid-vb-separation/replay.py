"""Refit boundary replications to check the saved outputs on the pinned stack."""

import argparse
from concurrent.futures import ProcessPoolExecutor

from backend import HERE
from experiment import ARMS, REPS, generate, one, probabilities
from grid_vb import train_only
from verify import decode, load
import numpy as np


def replay(workers):
    saved = load(HERE / "results.csv")
    jobs = [(i, arm) for i in [min(REPS), max(REPS)] for arm in ARMS]
    with ProcessPoolExecutor(workers) as pool:
        for job, result in zip(jobs, pool.map(one, jobs)):
            for key, value in result.items():
                if key.endswith("_seconds"):
                    continue
                expected = saved[job][key]
                if isinstance(value, str):
                    if value != expected:
                        raise ValueError(f"{job} mismatch in {key}")
                else:
                    np.testing.assert_allclose(
                        value,
                        float(expected),
                        atol=1e-10,
                        rtol=0,
                        err_msg=f"{job} mismatch in {key}",
                    )
            print("Matched", job, flush=True)
    # Numerical sensitivity only. Never replace a stored classification.
    for (rep, arm), row in saved.items():
        diff = decode(row["grid_labels"], 120) != decode(row["recheck_labels"], 120)
        if not diff.any():
            continue
        train, test, _, seed = generate(rep, arm)
        post, info = train_only(train, seed)
        point = post.point(*info["choice"])
        for i in np.flatnonzero(diff):
            for offset in (5211, 7211):
                q = probabilities(test.take([i]), point, 13, seed + offset)
                print(rep, arm, "test index", i, "8192 draws", q.round(6))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=2)
    replay(parser.parse_args().workers)
