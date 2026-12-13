"""Check predictions with the archive's 32 posterior draws and 256 inner points."""

import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from backend import Params, integrate
from panels import SEEDS, sample, parameters
from repo_fit import TEST_IDS
from repo_check import cached
from repo_pool import pool
import numpy as np
from scipy.special import logsumexp
from sklearn.metrics import adjusted_rand_score

CHECK_IDS = TEST_IDS


def predictive(d, params, seed):
    # Binary specialization of period3-final-extension/bayes.py:predictive.
    # Average joint probabilities over draws before normalizing over classes.
    terms = []
    for j, p in enumerate(params):
        terms.append(integrate(d, p, 8, seed + 11 * j)["logm"] + np.log(p.pi))
    joint = logsumexp(terms, axis=0) - np.log(len(terms))
    marginal = logsumexp(joint, axis=1)
    tau = np.exp(joint - marginal[:, None])
    np.testing.assert_allclose(tau.sum(1), 1, atol=1e-11, rtol=0)
    return tau, marginal.mean()


def check(task):
    folder, start, i = task
    rule = json.loads((folder / f"{start}-rule.json").read_text(encoding="utf8"))[
        "best"
    ]
    _, pairs, f = cached(folder, start, i)
    raw = [
        Params(p.astype(float), b.astype(float), a.astype(float))
        for p, b, a in zip(f["dp"], f["db"], f["da"])
    ]
    chosen = [pool(p, pairs, rule["row"], rule["column"], rule["smooth"]) for p in raw]
    _, test, truth, _ = sample(i, parameters())
    seed = SEEDS[i - 1]["test_integration_seed"] + 2100
    row = dict(start=start, rep=i)
    for name, params in (("raw", raw), ("chosen", chosen)):
        tau, ll = predictive(test, params, seed)
        labels = tau.argmax(1)
        row[name] = adjusted_rand_score(truth[1], labels)
        row[name + "_ll"] = ll
        row[name + "_labels"] = "".join(map(str, labels))
    return row


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    jobs = [(args.folder, s, i) for i in CHECK_IDS for s in ("default", "crossed")]
    with (args.folder / "posterior.csv").open(
        "x", encoding="utf8", newline=""
    ) as f, ProcessPoolExecutor(args.workers) as ex:
        for j, row in enumerate(ex.map(check, jobs)):
            if j == 0:
                w = csv.DictWriter(f, fieldnames=list(row), lineterminator="\n")
                w.writeheader()
            w.writerow(row)
            f.flush()
            print(row["start"], row["rep"], row["raw"], row["chosen"], flush=True)
