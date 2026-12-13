"""Locked paired simulation. Outputs one auditable row per scenario and replicate."""

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

from backend import integrate
from features import validate, preprocess
from grid_vb import train_only, fit
from panels import sample, parameters
import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import adjusted_rand_score


REPS = range(151, 201)
PILOT = range(801, 807)
BASE_SCALE = float(np.trace(parameters().D[0]))
# (total coefficient variance, row contrast multiplier); same floor in every band arm
ARMS = {
    "original": (None, 1.0),
    "equal_trace": (BASE_SCALE, 1.0),
    "high_trace": (9.0, 1.0),
    "moderate": (6.0, 1.4),
    "strong": (9.0, 1.8),
}
TARGET = "strong"


def generate(rep, arm):
    scale, row = ARMS[arm]
    return sample(rep, parameters(scale, row=row))


def probabilities(d, p, power, seed):
    out = integrate(d, p, power, seed)
    tau = out["tau"]
    if not np.isfinite(out["ll"]) or not np.all((tau >= 0) & (tau <= 1 + 1e-12)):
        raise ArithmeticError("Invalid predictions")
    np.testing.assert_allclose(tau.sum(1), 1, rtol=0, atol=1e-11)
    return tau


def encode(a):
    return "".join(map(str, a))


def one(task):
    rep, arm = task
    train, test, truth, seed = generate(rep, arm)
    validate(test, 120)
    tic = perf_counter()
    post, info = train_only(train, seed)
    a, b = info["choice"]
    point = post.point(a, b)
    fitted = perf_counter()
    primary = probabilities(test, point, 9, seed + 702)
    predicted = perf_counter()
    # Secondary contrasts are fixed in advance; none feeds back into selection.
    weak, weak_info = fit(train, preprocess(train, seed)[0], anchored=False)
    variants = dict(
        grid=primary,
        recheck=probabilities(test, point, 10, seed + 2083),
        separate=probabilities(test, post.point(0, 0), 9, seed + 702),
        shared=probabilities(test, post.point(1, 1), 9, seed + 702),
        weak=probabilities(test, weak.point(0, 0), 9, seed + 702),
    )
    train_prob = probabilities(train, point, 6, seed + 126)
    # Only here use labels. Learn a permutation from train for auxiliary scores.
    ztrain, ztest = truth
    cm = np.eye(4)[ztrain].T @ train_prob
    _, order = linear_sum_assignment(-cm)
    aligned = primary[:, order]
    pred = aligned.argmax(1)
    selected = info["selection"]
    fits = [selected["fit"], info["fit"], weak_info]
    metrics = dict(
        rep=rep,
        arm=arm,
        init_inner=selected["preprocessing"]["method"],
        init_full=info["features"]["method"],
        row=a,
        column=b,
        grid_points=len(selected["grid"]),
        valid_ll=max(x["score"] for x in selected["grid"]),
        inner_steps=fits[0]["steps"],
        full_steps=fits[1]["steps"],
        weak_steps=fits[2]["steps"],
        converged=int(all(f["converged"] for f in fits)),
        fit_seconds=fitted - tic,
        test_seconds=predicted - fitted,
        accuracy=np.mean(pred == ztest),
        row_acc=np.mean(pred // 2 == ztest // 2),
        col_acc=np.mean(pred % 2 == ztest % 2),
        brier=np.mean(((aligned - np.eye(4)[ztest]) ** 2).sum(1)),
        changed=int(np.sum(primary.argmax(1) != variants["recheck"].argmax(1))),
    )
    for name, tau in variants.items():
        label = tau.argmax(1)
        metrics[name] = adjusted_rand_score(ztest, label)
        metrics[name + "_labels"] = encode(label)
    metrics["train_order"] = encode(order)
    return metrics


def run(output, workers, pilot=False):
    ids = PILOT if pilot else REPS
    tasks = [(i, arm) for i in ids for arm in ARMS]
    with output.open("x", newline="", encoding="utf8") as file, ProcessPoolExecutor(
        workers
    ) as pool:
        for i, result in enumerate(pool.map(one, tasks), 1):
            if i == 1:
                writer = csv.DictWriter(
                    file, fieldnames=list(result), lineterminator="\n"
                )
                writer.writeheader()
            writer.writerow(result)
            file.flush()
            if i % 10 == 0:
                print(f"{i}/{len(tasks)} completed", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="A new CSV path")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument(
        "--pilot", action="store_true", help="Use only the disjoint pilot IDs"
    )
    args = parser.parse_args()
    run(args.output, args.workers, args.pilot)
