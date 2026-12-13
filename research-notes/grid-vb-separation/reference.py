"""Known-parameter comparator kept apart from all fitting and selection."""

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from experiment import ARMS, REPS, encode, probabilities
from panels import parameters, sample
from sklearn.metrics import adjusted_rand_score


def reference(task):
    rep, arm = task
    scale, row = ARMS[arm]
    p = parameters(scale, row=row)
    _, test, truth, seed = sample(rep, p)
    # Full-rank D, no parameter estimation, 1024 proposal draws per subject and class.
    label = probabilities(test, p, 10, seed + 3201).argmax(1)
    return rep, arm, adjusted_rand_score(truth[1], label), encode(label)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    with args.output.open("x", newline="", encoding="utf8") as f, ProcessPoolExecutor(
        args.workers
    ) as pool:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["rep", "arm", "reference", "reference_labels"])
        for result in pool.map(reference, [(i, arm) for i in REPS for arm in ARMS]):
            writer.writerow(result)
            f.flush()
