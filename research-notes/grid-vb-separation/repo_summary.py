"""Verify every stored hard classification and report paired Monte Carlo intervals."""

import argparse
import csv
import json
from pathlib import Path

from panels import sample, parameters
from repo_fit import TEST_IDS, PILOT_IDS
from repo_pp import CHECK_IDS
from reference import reference
from verify import ari, decode, require, interval
import numpy as np


def records(path):
    with path.open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def write_reference(folder):
    # Never used during training, pairing or tuning.
    with (folder / "original-reference.csv").open(
        "x", newline="", encoding="utf8"
    ) as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["rep", "arm", "reference", "reference_labels"])
        for i in TEST_IDS:
            writer.writerow(reference((i, "original")))


def scores(rows, ids, keys):
    require(
        [int(r["rep"]) for r in rows] == list(ids), "Missing or duplicated test rows"
    )
    result = {k: np.array([float(r[k]) for r in rows]) for k in keys}
    for j, row in enumerate(rows):
        z = sample(ids[j], parameters())[2][1]
        for k in keys:
            labels = decode(row[k + "_labels"], 120)
            np.testing.assert_allclose(ari(z, labels), result[k][j], atol=1e-13, rtol=0)
    return result


def report(name, x):
    avg, lo, hi = interval(x)
    print(f"{name:25s} {avg: .6f} [{lo: .6f}, {hi: .6f}]  n={len(x)}")


def audit(folder):
    require(not set(PILOT_IDS) & set(TEST_IDS), "Pilot leakage")
    ref = scores(records(folder / "original-reference.csv"), TEST_IDS, ["reference"])[
        "reference"
    ]
    report("Known parameters", ref)
    pp = records(folder / "posterior.csv")
    require(len(pp) == 2 * len(CHECK_IDS), "Wrong posterior prediction count")
    for start in ("default", "crossed"):
        rule = json.loads((folder / f"{start}-rule.json").read_text(encoding="utf8"))
        best = max(rule["grid"], key=lambda x: (x["score"], not x["smooth"]))
        require(
            rule["start"] == start and rule["best"] == best, "Calibration rule mismatch"
        )
        print(start, best)
        rows = records(folder / f"{start}-scores.csv")
        require(
            all(
                r["start"] == start and float(r["last"]) >= float(r["first"])
                for r in rows
            ),
            "Wrong start or ELBO",
        )
        d = scores(rows, TEST_IDS, ["raw", "shared", "lag", "chosen"])
        for k, v in d.items():
            report(k, v)
        diff = d["chosen"] - d["raw"]
        report("Chosen - raw", diff)
        report("Chosen - shared", d["chosen"] - d["shared"])
        report("Chosen - reference", d["chosen"] - ref)
        report(
            "LL gain per subject",
            np.array([float(r["chosen_ll"]) - float(r["raw_ll"]) for r in rows]),
        )
        print("Wins/ties/losses", (diff > 0).sum(), (diff == 0).sum(), (diff < 0).sum())
        vals = scores(
            [r for r in pp if r["start"] == start], CHECK_IDS, ["raw", "chosen"]
        )
        report("Posterior raw", vals["raw"])
        report("Posterior chosen", vals["chosen"])
        report("Posterior gain", vals["chosen"] - vals["raw"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--write-reference", action="store_true")
    args = parser.parse_args()
    if args.write_reference:
        write_reference(args.folder)
    audit(args.folder)
