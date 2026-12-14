"""Independent Poisson test scores, retaining every panel including identical rows."""

import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from backend import Params, integrate
from count_panels import count_parameters, sample_count
from count_fit import ARMS, filename, tasks
from repo_pool import partners, pool
from scipy.special import logsumexp, softmax
from sklearn.metrics import adjusted_rand_score
import numpy as np


def compress(d):
    # Only for prediction on a common design. Restore all subjects before scoring.
    if not d.mask.all() or not np.all(d.x == d.x[0]):
        raise ValueError("Cannot reuse the same integral on different designs")
    _, idx, inv = np.unique(d.y, axis=0, return_index=True, return_inverse=True)
    return d.take(idx), inv.reshape(-1)


def zero_ceiling(y, z):
    # Pairs of zero trajectories from different true classes must be false positives.
    counts = np.bincount(z[y.sum(1) == 0], minlength=4)
    forced = counts.sum() ** 2 - counts @ counts
    return 1 - forced / (len(z) * (len(z) - 1))


def diagnostics(trace):
    # src/vb.py records a bound per subject without the data-only factorial term.
    # Differencing removes that constant. Divide by visits to compare scales.
    checks = trace[-6:, 1] / 50
    drift = abs(checks[-3:].mean() - checks[:3].mean())
    spread = np.ptp(checks[-3:])
    improved = trace[-1, 1] >= trace[0, 1]
    return dict(
        improved=int(improved),
        drift=drift,
        spread=spread,
        plateau=int(improved and drift <= 0.01 and spread <= 0.05),
        strict=int(improved and drift <= 0.002 and spread <= 0.01),
    )


def probabilities(d, draws, power, seed):
    # Same likelihood average as bayes.py, with a common shift per subject.
    # Count magnitudes can make direct subtraction lose digits.
    terms = np.stack(
        [
            integrate(d, p, power, seed + 11 * j)["logm"] + np.log(p.pi)
            for j, p in enumerate(draws)
        ]
    )
    if not np.isfinite(terms).all():
        raise ArithmeticError("Nonfinite joint log probability")
    terms -= terms.max(axis=(0, 2), keepdims=True)
    return softmax(logsumexp(terms, axis=0), axis=1)


def evaluate(arg):
    folder, job = arg
    i, arm, start, steps = job
    truth = count_parameters(ARMS[arm])
    (train, _), (test, z), seed = sample_count(i, truth)
    row = dict(
        rep=i,
        arm=arm,
        start=start,
        steps=steps,
        train_zero=int((train.y.sum(1) == 0).sum()),
        test_zero=int((test.y.sum(1) == 0).sum()),
        train_max=int(train.y.max()),
        train_mean=train.y.mean(),
        ceiling=zero_ceiling(test.y, z),
    )
    with np.load(filename(folder, job), allow_pickle=False) as a:
        f = dict(a)
    if json.loads(str(f["job"])) != list(job):
        raise ValueError("Wrong cached task")
    row["status"] = str(f["status"])
    if row["status"] != "ok":
        return row
    if (
        int(f["fit_seed"]) != seed["fit_seed"]
        or int(f["init_seed"]) != seed["init_seed"]
    ):
        raise ValueError("Wrong seed")
    tr = f["trace"]
    row.update(
        diagnostics(tr),
        seconds=float(f["seconds"]),
        max_pi=f["pi"].max(),
        trace=json.dumps(tr.tolist(), separators=(",", ":")),
    )
    p = Params(f["pi"], f["beta"], f["A"])
    d, inv = compress(test)
    s = seed["test_integration_seed"]

    def add(name, tau):
        np.testing.assert_allclose(tau.sum(1), 1, atol=1e-11, rtol=0)
        if not np.all(tau >= 0):
            raise ValueError("Invalid probabilities")
        pred = tau.argmax(1)[inv]
        row[name] = adjusted_rand_score(z, pred)
        row[name + "_labels"] = "".join(map(str, pred))
        if name == "posterior":
            row["largest"] = np.bincount(pred, minlength=4).max() / len(pred)
            row["classes"] = len(np.unique(pred))

    # Integrate the original VB draws with the repository's posterior rule.
    # The omitted log(y!) is identical in each class and cancels in tau.
    draws = [
        Params(pi.astype(float), b.astype(float), a.astype(float))
        for pi, b, a in zip(f["dp"], f["db"], f["da"])
    ]
    add("posterior", probabilities(d, draws, 8, s + 2100))
    add("point", probabilities(d, [p], 9, s))
    if steps == 650:
        grouped = pool(p, partners(p, start), 1.0, 1.0)
        add("pooled", probabilities(d, [grouped], 9, s))
        add("recheck", probabilities(d, [p], 10, s + 317))
        if start == "default":
            add("reference", probabilities(d, [truth], 10, s + 3201))
    return row


def save(rows, path):
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("x", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("--long", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    jobs = tasks(args.long)
    results = []
    if args.output.exists():
        raise FileExistsError(args.output)
    with ProcessPoolExecutor(args.workers) as ex:
        for row in ex.map(evaluate, [(args.folder, j) for j in jobs]):
            results.append(row)
            if len(results) % 8 == 0:
                print(len(results), len(jobs), flush=True)
    save(results, args.output)
