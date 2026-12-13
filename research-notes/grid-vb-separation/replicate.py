"""A second untouched seed block. Repeat the frozen primary estimator only."""

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from experiment import ARMS, PILOT, REPS, encode, generate, probabilities
from grid_vb import train_only
from verify import ari, decode, interval, require
import numpy as np

REPEAT = range(201, 301)


def repeat(task):
    rep, arm = task
    train, test, truth, seed = generate(rep, arm)
    post, info = train_only(train, seed)
    a, b = info["choice"]
    pred = probabilities(test, post.point(a, b), 9, seed + 702).argmax(1)
    ok = info["fit"]["converged"] and info["selection"]["fit"]["converged"]
    return rep, arm, a, b, int(ok), ari(truth[1], pred), encode(pred)


def run(path, workers):
    tasks = [(i, k) for i in REPEAT for k in ARMS]
    with path.open("x", newline="", encoding="utf8") as f, ProcessPoolExecutor(
        workers
    ) as pool:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            ["rep", "arm", "row", "column", "converged", "grid", "grid_labels"]
        )
        for i, result in enumerate(pool.map(repeat, tasks), 1):
            writer.writerow(result)
            f.flush()
            if i % 50 == 0:
                print(f"{i}/{len(tasks)} completed", flush=True)


def verify(path):
    require(set(REPEAT).isdisjoint(set(PILOT) | set(REPS)), "Overlapping seed blocks")
    with path.open(encoding="utf8", newline="") as f:
        rows = list(csv.DictReader(f))
    require(len(rows) == len(REPEAT) * len(ARMS), "Wrong row count")
    require(
        {(int(r["rep"]), r["arm"]) for r in rows}
        == {(i, k) for i in REPEAT for k in ARMS},
        "Missing or duplicated runs",
    )
    for r in rows:
        z = generate(int(r["rep"]), r["arm"])[2][1]
        np.testing.assert_allclose(
            ari(z, decode(r["grid_labels"], 120)), float(r["grid"]), rtol=0, atol=1e-13
        )
    for k in ARMS:
        v = np.array([float(r["grid"]) for r in rows if r["arm"] == k])
        ok = sum(int(r["converged"]) for r in rows if r["arm"] == k)
        m, lo, hi = interval(v)
        print(
            f"{k:12s} {m:.5f} [{lo:.5f}, {hi:.5f}] >0.90: {(v>.9).sum()}/{len(v)}, converged: {ok}/{len(v)}"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    if not args.verify_only:
        run(args.path, args.workers)
    verify(args.path)
