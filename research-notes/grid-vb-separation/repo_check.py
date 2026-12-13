"""Select simple pooling on disjoint pilots, then score the original scenario."""

import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from backend import Params
from panels import SEEDS, parameters, sample
from repo_fit import cache_path, PILOT_IDS, TEST_IDS, STEPS
from repo_pool import partners, pool, tune
from model import integrate
import numpy as np
from sklearn.metrics import adjusted_rand_score


def cached(folder, start, i):
    with np.load(cache_path(folder, start, i), allow_pickle=False) as f:
        info = dict(f)
    if (
        int(info["rep"]) != i
        or int(info["init_seed"]) != SEEDS[i - 1]["init_seed"]
        or int(info["fit_seed"]) != SEEDS[i - 1]["fit_seed"]
        or info["trace"][-1, 0] != STEPS
    ):
        raise ValueError("Mismatched cached run")
    p = Params(info["pi"], info["beta"], info["A"])
    return p, partners(p, start), info


def calibrate(folder, start):
    pilots = []
    for i in PILOT_IDS:
        p, pairs, _ = cached(folder, start, i)
        valid = sample(i, parameters())[1]
        pilots.append((valid, p, pairs, SEEDS[i - 1]["test_integration_seed"]))
    best, grid = tune(pilots)
    print(start, best, flush=True)
    with (folder / f"{start}-rule.json").open("x", encoding="utf8") as f:
        json.dump(dict(start=start, best=best, grid=grid), f, allow_nan=False, indent=2)
        f.write("\n")


def score(task):
    folder, start, i, rule = task
    p, pairs, info = cached(folder, start, i)
    test = sample(i, parameters())
    d, truth = test[1], test[2][1]
    seed = SEEDS[i - 1]["test_integration_seed"]
    fitted = pool(p, pairs, rule["row"], rule["column"], rule["smooth"])
    est = {
        "raw": p,
        "shared": pool(p, pairs, 1, 1),
        "lag": pool(p, pairs, 1, 1, True),
        "chosen": fitted,
    }
    row = dict(
        start=start,
        rep=i,
        seconds=float(info["seconds"]),
        first=float(info["trace"][0, 1]),
        last=float(info["trace"][-1, 1]),
    )
    for name, par in est.items():
        out = integrate(d, par, 9, seed)
        tau = out["tau"]
        np.testing.assert_allclose(tau.sum(1), 1, rtol=0, atol=1e-11)
        labels = tau.argmax(1)
        row[name] = adjusted_rand_score(truth, labels)
        row[name + "_ll"] = out["ll"] / d.n
        row[name + "_labels"] = "".join(map(str, labels))
    return row


def evaluate(folder, start, workers):
    rule = json.loads((folder / f"{start}-rule.json").read_text(encoding="utf8"))
    if rule["start"] != start or set(PILOT_IDS) & set(TEST_IDS):
        raise ValueError("Invalid calibration split")
    tasks = [(folder, start, i, rule["best"]) for i in TEST_IDS]
    with (folder / f"{start}-scores.csv").open(
        "x", newline="", encoding="utf8"
    ) as f, ProcessPoolExecutor(workers) as ex:
        for j, row in enumerate(ex.map(score, tasks)):
            if j == 0:
                writer = csv.DictWriter(f, fieldnames=list(row), lineterminator="\n")
                writer.writeheader()
            writer.writerow(row)
            f.flush()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--start", choices=["default", "crossed"], required=True)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--calibrate", action="store_true")
    args = parser.parse_args()
    if args.calibrate:
        calibrate(args.folder, args.start)
    else:
        evaluate(args.folder, args.start, args.workers)
