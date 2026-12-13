"""Audit paired runs and summarize Monte Carlo uncertainty over replications."""

import argparse
import csv
from pathlib import Path

from experiment import ARMS, REPS, PILOT, TARGET, generate
from panels import SEEDS
import numpy as np
from scipy.stats import t
from sklearn.metrics import adjusted_rand_score

METHODS = ["grid", "recheck", "weak", "separate", "shared", "reference"]


def require(test, message):
    if not test:
        raise ValueError(message)


def ari(a, b):
    """Count ordered pairs directly and cross-check the conventional implementation."""
    counts = np.bincount(4 * a + b, minlength=16).reshape(4, 4)

    def pairs(x):
        return int((x * (x - 1)).sum())

    A, B, C, N = (
        pairs(counts.sum(0)),
        pairs(counts.sum(1)),
        pairs(counts),
        len(a) * (len(a) - 1),
    )
    denom = (A + B) * N - 2 * A * B
    value = (2 * C * N - 2 * A * B) / denom if denom else 1.0
    np.testing.assert_allclose(value, adjusted_rand_score(a, b), atol=1e-13, rtol=0)
    return value


def decode(s, n):
    require(len(s) == n and set(s) <= set("0123"), "Invalid labels")
    return np.array(list(s), dtype=int)


def load(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    keyed = {(int(r["rep"]), r["arm"]): r for r in rows}
    require(len(keyed) == len(rows), "Duplicate replication ID within arm")
    require(
        set(keyed) == {(rep, arm) for rep in REPS for arm in ARMS},
        "Missing or unexpected runs",
    )
    return keyed


def audit(path, reference):
    require(set(REPS).isdisjoint(PILOT), "Pilot overlaps evaluation")
    streams = [
        s[field] for s in SEEDS for field in ("data_seed", "test_seed", "init_seed")
    ]
    require(len(streams) == len(set(streams)), "Overlapping seed streams")
    rows = load(path)
    refs = load(reference)
    for (rep, arm), row in rows.items():
        row.update(refs[rep, arm])
        z = generate(rep, arm)[2][1]
        for method in METHODS:
            pred = decode(row[method + "_labels"], len(z))
            np.testing.assert_allclose(
                float(row[method]), ari(z, pred), atol=1e-13, rtol=0
            )
        first = decode(row["grid_labels"], len(z))
        second = decode(row["recheck_labels"], len(z))
        require(
            (first != second).sum() == int(row["changed"]),
            "Integration discrepancy count",
        )
        order = decode(row["train_order"], 4)
        require(len(set(order)) == 4, "Invalid training permutation")
        aligned = np.argsort(order)[first]
        for name, score in [
            ("accuracy", aligned == z),
            ("row_acc", aligned // 2 == z // 2),
            ("col_acc", aligned % 2 == z % 2),
        ]:
            np.testing.assert_allclose(
                float(row[name]), score.mean(), atol=1e-13, rtol=0
            )
        require(
            0 <= float(row["brier"]) <= 2 and np.isfinite(float(row["valid_ll"])),
            "Nonfinite score",
        )
        for name in ["row", "column"]:
            require(float(row[name]) * 8 in range(9), "Strength outside grid")
        require(9 <= int(row["grid_points"]) <= 25, "Wrong number of candidates")
        for name, endpoint in [("separate", 0), ("shared", 1)]:
            if float(row["row"]) == float(row["column"]) == endpoint:
                require(
                    row["grid_labels"] == row[name + "_labels"],
                    "Grid endpoint mismatch",
                )
    return rows


def interval(values):
    m = np.mean(values)
    half = t.ppf(0.975, len(values) - 1) * np.std(values, ddof=1) / np.sqrt(len(values))
    return m, m - half, m + half


def summarize(rows):
    def vector(arm, field):
        return np.array([float(rows[rep, arm][field]) for rep in REPS])

    summary = []
    for arm in ARMS:
        values = vector(arm, "grid")
        m, lo, hi = interval(values)
        line = dict(
            arm=arm,
            n=len(values),
            grid=m,
            lo=lo,
            hi=hi,
            sd=values.std(ddof=1),
            minimum=values.min(),
            median=np.median(values),
            maximum=values.max(),
            above_090=int(np.sum(values > 0.90)),
            converged=int(vector(arm, "converged").sum()),
            changed=int(vector(arm, "changed").sum()),
            band_starts=sum(rows[i, arm]["init_full"] == "band" for i in REPS),
        )
        for key in METHODS[1:] + [
            "accuracy",
            "row_acc",
            "col_acc",
            "brier",
            "row",
            "column",
            "fit_seconds",
            "test_seconds",
        ]:
            line[key] = vector(arm, key).mean()
        for method in ["separate", "shared", "weak"]:
            delta = values - vector(arm, method)
            line.update(
                zip([method + "_gain", method + "_lo", method + "_hi"], interval(delta))
            )
        summary.append(line)
        print(
            f"{arm:12s} {m:.5f} [{lo:.5f}, {hi:.5f}]  >0.90: {line['above_090']}/{len(values)}  all converged: {line['converged']}/{len(values)}"
        )
    delta = vector(TARGET, "grid") - vector("original", "grid")
    print(
        "Paired target minus original, mean and 95% interval:",
        np.round(interval(delta), 6),
    )
    print("Primary mean > 0.90:", bool(vector(TARGET, "grid").mean() > 0.90))
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("--save", type=Path, help="New path for a summary CSV")
    args = parser.parse_args()
    summary = summarize(audit(args.results, args.reference))
    if args.save:
        with args.save.open("x", newline="", encoding="utf8") as f:
            writer = csv.DictWriter(f, fieldnames=list(summary[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(summary)
