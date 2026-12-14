"""Validate task counts, partitions, ELBO diagnostics and paired sensitivity."""

import argparse
import csv
import json
from pathlib import Path

from count_panels import count_parameters, sample_count
from count_fit import tasks, REPS, ARMS, STARTS
from count_eval import diagnostics
from verify import decode, ari, interval, require
import numpy as np


def read_run(path, long, jobs=None):
    with path.open(encoding="utf8", newline="") as f:
        rows = list(csv.DictReader(f))
    if jobs is None:
        jobs = tasks(long)
    require(len(rows) == len(jobs), "Incorrect number of runs")
    out = {}
    for job, row in zip(jobs, rows):
        i, arm, start, steps = job
        require(
            job == (int(row["rep"]), row["arm"], row["start"], int(row["steps"])),
            "Missing or misordered run",
        )
        require(row["status"] == "ok", f"Failed fit at {job}, no partial summary")
        (d, _), (t, z), _ = sample_count(i, count_parameters(ARMS[arm]))
        zero = t.y.sum(1) == 0
        require(
            int(row["train_zero"]) == (d.y.sum(1) == 0).sum(), "Training zero mismatch"
        )
        require(int(row["test_zero"]) == zero.sum(), "Test zero mismatch")
        require(int(row["train_max"]) == d.y.max(), "Training max mismatch")
        np.testing.assert_allclose(
            float(row["train_mean"]), d.y.mean(), atol=1e-12, rtol=0
        )
        # Independent enumeration of guaranteed false positive pairs.
        bad = np.sum(
            np.triu((zero[:, None] & zero[None, :]) & (z[:, None] != z[None, :]), 1)
        )
        bound = 1 - 2 * bad / (t.n * (t.n - 1))
        np.testing.assert_allclose(bound, float(row["ceiling"]), atol=1e-13, rtol=0)
        series = np.array(json.loads(row["trace"]))
        require(np.isfinite(series).all(), "Nonfinite trace")
        np.testing.assert_array_equal(series[:, 0], [*range(1, steps, 50), steps])
        for k, v in diagnostics(series).items():
            np.testing.assert_allclose(float(row[k]), v, atol=1e-13, rtol=0)
        methods = ["posterior", "point"]
        if not long:
            methods += ["pooled", "recheck"]
            if start == "default":
                methods.append("reference")
        for k in methods:
            label = decode(row[k + "_labels"], t.n)
            require(len(np.unique(label[zero])) <= 1, "Inconsistent zero predictions")
            score = ari(z, label)
            np.testing.assert_allclose(float(row[k]), score, rtol=0, atol=1e-13)
            require(score <= bound + 1e-12, "Violated pair bound")
            if k == "posterior":
                require(
                    int(row["classes"]) == len(np.unique(label)), "Class count mismatch"
                )
                np.testing.assert_allclose(
                    float(row["largest"]), np.bincount(label).max() / t.n
                )
        out[i, arm, start] = row
    return out


def summarize(main, long):
    results = []
    for run, steps in ((main, 650), (long, 1300)):
        for arm in ARMS:
            for start in STARTS:
                if (REPS[0], arm, start) not in run:
                    continue
                keys = [(i, arm, start) for i in REPS]
                group = [run[key] for key in keys]

                def vector(k):
                    return np.array([float(row[k]) for row in group])

                x = vector("posterior")
                m, lo, hi = interval(x)
                item = dict(
                    arm=arm,
                    start=start,
                    steps=steps,
                    n=len(x),
                    posterior=m,
                    lo=lo,
                    hi=hi,
                    min_ari=x.min(),
                    max_ari=x.max(),
                    above_09=int((x > 0.9).sum()),
                    all_classes=int((vector("classes") == 4).sum()),
                    avg_largest=vector("largest").mean(),
                    test_zero=vector("test_zero").mean() / 120,
                    ceiling=vector("ceiling").mean(),
                    point=vector("point").mean(),
                    improved=int(vector("improved").sum()),
                    plateau=int(vector("plateau").sum()),
                    strict=int(vector("strict").sum()),
                    median_drift=np.median(vector("drift")),
                    max_drift=vector("drift").max(),
                    seconds=vector("seconds").mean(),
                )
                if steps == 650:
                    item["pooled"] = vector("pooled").mean()
                    item["point_recheck"] = vector("recheck").mean()
                    item["reference"] = np.mean(
                        [float(main[i, arm, "default"]["reference"]) for i in REPS]
                    )
                    item["changed"] = sum(
                        int(
                            np.sum(
                                decode(r["point_labels"], 120)
                                != decode(r["recheck_labels"], 120)
                            )
                        )
                        for r in group
                    )
                    delta = x - np.array(
                        [float(main[i, arm, "default"]["posterior"]) for i in REPS]
                    )
                    if start != "default":
                        item.update(
                            zip(["gain", "gain_lo", "gain_hi"], interval(delta))
                        )
                else:
                    delta = x - np.array([float(main[k]["posterior"]) for k in keys])
                    item.update(
                        zip(["extra_gain", "extra_lo", "extra_hi"], interval(delta))
                    )
                    item["repeat_ari"] = np.mean(
                        [
                            ari(
                                decode(main[k]["posterior_labels"], 120),
                                decode(long[k]["posterior_labels"], 120),
                            )
                            for k in keys
                        ]
                    )
                print(
                    f"{steps} {arm} {start}  ARI {m:.5f} [{lo:.5f}, {hi:.5f}], above .90 {item['above_09']}/{len(x)}, plateau {item['plateau']}/{len(x)}, strict {item['strict']}/{len(x)}"
                )
                results.append(item)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("main", type=Path)
    parser.add_argument("long", type=Path)
    parser.add_argument("--followup", type=Path)
    parser.add_argument("--save", type=Path)
    args = parser.parse_args()
    main = read_run(args.main, False)
    long = read_run(args.long, True)
    summary = summarize(main, long)
    if args.followup:
        jobs = [(*key, 2600) for key, r in long.items() if int(r["strict"]) == 0]
        for key, row in read_run(args.followup, True, jobs).items():
            print(
                "Follow-up only", key, "strict", row["strict"], "ARI", row["posterior"]
            )
    if args.save:
        with args.save.open("x", encoding="utf8", newline="") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=list(dict.fromkeys(k for r in summary for k in r)),
                lineterminator="\n",
            )
            writer.writeheader()
            writer.writerows(summary)
