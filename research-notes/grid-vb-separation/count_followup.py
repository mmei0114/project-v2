"""Longer diagnostic runs on strict-screen failures, with primary scores unchanged."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from count_fit import run
from count_eval import evaluate, save
from count_audit import read_run


def rerun(arg):
    job, status = run(arg)
    if status != "ok":
        raise RuntimeError((job, status))
    return evaluate(arg)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("long", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    rows = read_run(args.long, True)
    jobs = [
        (args.folder, (*key, 2600)) for key, r in rows.items() if int(r["strict"]) == 0
    ]
    if jobs:
        with ProcessPoolExecutor(2) as pool:
            save(list(pool.map(rerun, jobs)), args.output)
    else:
        print("No further checks needed")
