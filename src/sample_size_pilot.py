"""Run the frozen estimator and certificate on fresh sample-size pilot datasets."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import platform
import resource
import subprocess
import sys
from threading import Event, Thread
from time import perf_counter, process_time
import traceback

import numpy as np
import psutil
from threadpoolctl import threadpool_info, threadpool_limits

from adaptive_mcem import fitted
from convergence_reference import as_dict
from guarded_validation import Precision
from model import Params, initialize, loadings, simulate
from study import atomic_json, learned_metrics, oracle_metrics
from validate_fixed_endpoint import BASE_CONFIG, CONFIG, STUDY, digest, finish, fit, protocol, read

PILOT = Path("configs/sample_size_pilot.json")
ROOT = Path("results/sample-size-pilot")


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def rss_peak():
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(peak if platform.system() == "Darwin" else 1024 * peak)


def machine():
    return dict(system=platform.platform(), logical_cpus=os.cpu_count(),
                physical_cpus=psutil.cpu_count(logical=False),
                physical_ram_bytes=psutil.virtual_memory().total)


class Profiler:
    def __init__(self, directory, interval):
        self.process = psutil.Process()
        self.start = perf_counter()
        self.cpu_start = process_time()
        self.stage = "startup"
        self.stop = Event()
        self.phases = []
        with (directory / "resources.jsonl").open("a") as handle:
            handle.write(json.dumps(dict(event="attempt_start", pid=os.getpid(), utc=utc_now())) + "\n")
        self.sampler = Thread(target=self.sample, args=(directory, interval), daemon=True)
        self.sampler.start()

    def sample(self, directory, interval):
        psutil.cpu_percent()
        with (directory / "resources.jsonl").open("a", buffering=1) as handle:
            while True:
                row = dict(elapsed=perf_counter() - self.start, stage=self.stage,
                           rss_bytes=self.process.memory_info().rss, peak_rss_bytes=rss_peak(),
                           cpu_seconds=process_time() - self.cpu_start,
                           host_cpu_percent=psutil.cpu_percent(),
                           host_available_bytes=psutil.virtual_memory().available)
                handle.write(json.dumps(row) + "\n")
                if self.stop.wait(interval):
                    return

    @contextmanager
    def phase(self, name):
        previous = self.stage
        self.stage = name
        start, cpu = perf_counter(), process_time()
        try:
            yield
        finally:
            self.phases.append(dict(name=name, wall_seconds=perf_counter() - start,
                                    cpu_seconds=process_time() - cpu, peak_rss_to_date_bytes=rss_peak()))
            self.stage = previous

    def close(self):
        wall, cpu = perf_counter() - self.start, process_time() - self.cpu_start
        self.stop.set()
        self.sampler.join()
        return dict(wall_seconds=wall, cpu_seconds=cpu, core_utilization_percent=100 * cpu / wall,
                    peak_rss_bytes=rss_peak(), phases=self.phases)


def read_pilot():
    pilot = read(PILOT)
    if digest(CONFIG) != pilot["frozen_protocol_sha256"]:
        raise ValueError("The endpoint protocol changed since the pilot was specified.")
    protocol()
    return pilot


def case_settings(n, rep, pilot, study):
    settings = dict(pilot["settings"], n=n)
    streams = np.random.SeedSequence([pilot["seed_base"], n, rep]).generate_state(5)
    seeds = dict(zip(("data", "test", "init", "fit", "oracle"), map(int, streams)))
    return dict(n=n, rep=rep, settings=settings, seeds=seeds, pilot_sha256=digest(PILOT),
                frozen_protocol_sha256=digest(CONFIG), oracle_power=study["oracle_power"],
                test_n=study["test_n"])


def run_case(n, rep):
    pilot, cfg, study = read_pilot(), protocol(), read(STUDY)
    spec = case_settings(n, rep, pilot, study)
    directory = ROOT / f"n{n}" / f"rep-{rep + 1:02d}"
    directory.mkdir(parents=True, exist_ok=True)
    result_path, spec_path = directory / "result.json", directory / "config.json"
    if spec_path.is_file() and read(spec_path) != spec:
        raise ValueError(f"A different case is saved at {directory}.")
    if result_path.is_file():
        return str(result_path), "cached"
    atomic_json(spec_path, spec)
    audit_path, fit_path = directory / "checkpoint-audit.json", directory / "checkpoint-fit.json"
    accepted_path = directory / "checkpoint-last-accepted.json"
    profile = Profiler(directory, pilot["sample_interval_seconds"])
    seeds = spec["seeds"]
    settings = spec["settings"].copy()
    K, p_dim, rank = (settings.pop(k) for k in ("K", "p", "r"))
    started = perf_counter()
    audit_sections = []
    last_kind, last_audit_wall, last_audit_cpu = "begin", None, None

    def log(item):
        nonlocal last_kind, last_audit_wall, last_audit_cpu
        row = dict(item, utc=utc_now(), pilot_elapsed=perf_counter() - started)
        with (directory / "iterations.jsonl").open("a") as handle:
            handle.write(json.dumps(row, allow_nan=False) + "\n")
        if item.get("kind") in ("accepted", "newton_accepted"):
            atomic_json(accepted_path, row)
        if last_audit_wall is not None:
            now, cpu = perf_counter(), process_time()
            kind = item["kind"]
            audit_sections.append(dict(from_event=last_kind, event=kind,
                                       wall_seconds=now - last_audit_wall,
                                       cpu_seconds=cpu - last_audit_cpu))
            last_kind, last_audit_wall, last_audit_cpu = kind, now, cpu
            profile.stage = f"certificate after {kind}"

    status = "error"
    try:
        with threadpool_limits(limits=pilot["native_threads"]):
            log(dict(kind="attempt_start", pid=os.getpid(), threads=threadpool_info()))
            with profile.phase("simulate"):
                d, labels, truth = simulate(seeds["data"], **settings)
                test, test_labels, test_truth = simulate(seeds["test"], **dict(settings, n=spec["test_n"]))
                main = dict(study["defaults"])
                main.pop("r")
                main.pop("K")
                _, _, main_truth = simulate(0, **main)
                if d.x.shape != (n, settings["T"], p_dim) or not all(
                    np.array_equal(getattr(par, key), getattr(main_truth, key))
                    for par in (truth, test_truth) for key in ("pi", "beta", "D")
                ):
                    raise ValueError("The pilot must use the exact primary DGP.")
            policy = Precision(d, read(BASE_CONFIG))
            if fit_path.is_file():
                checkpoint = read(fit_path)
                estimate, fit_record = fitted(checkpoint["p"]), checkpoint["run"]
                log(dict(kind="restored_fit_checkpoint"))
            else:
                with profile.phase("initialize"):
                    estimate = initialize(d, K, rank, seeds["init"], cfg["initialization"])
                    atomic_json(directory / "checkpoint-initial.json", as_dict(estimate))
                with profile.phase("frozen_fit"):
                    estimate, fit_record = fit(d, estimate, policy, cfg, seeds["fit"], log)
                    atomic_json(fit_path, dict(p=as_dict(estimate), run=fit_record))
            # The frozen audit starts with the same policy cache as the fit in an uninterrupted run.
            if audit_path.is_file():
                checkpoint = read(audit_path)
                audit, audit_sections = checkpoint["audit"], checkpoint["sections"]
                log(dict(kind="restored_audit_checkpoint"))
            else:
                with profile.phase("frozen_certificate"):
                    last_audit_wall, last_audit_cpu = perf_counter(), process_time()
                    audit = finish(estimate, policy, cfg, seeds["fit"], log, fit_record["moves"])
                    log(dict(kind="certificate_decision", **audit["certificate"]))
                    last_audit_wall = None
                    atomic_json(audit_path, dict(audit=audit, sections=audit_sections))
            with profile.phase("learned_assessment"):
                order = audit["likelihood"]["hermite"][-1]["order"]
                metrics = learned_metrics(d, labels, truth, test, test_labels, estimate, seeds["oracle"],
                                          evaluate=lambda dd, p, s: policy.hermite(p, order, d=dd))
            oracle = {}
            rank_oracle = Params(truth.pi, truth.beta, loadings(truth.D, rank))
            for model, par in (("full", truth), ("pca", rank_oracle)):
                with profile.phase(f"oracle_{model}"):
                    oracle[model] = dict(train=oracle_metrics(d, labels, par, seeds["oracle"], spec["oracle_power"], True),
                                         test=oracle_metrics(test, test_labels, par, seeds["oracle"] + 1,
                                                             spec["oracle_power"], True))
            payload = dict(spec=spec, truth=as_dict(truth), learned=metrics, oracle=oracle, run=fit_record,
                           certificate=audit["certificate"], likelihood=audit["likelihood"],
                           deterministic=audit["deterministic"], information=audit["information"],
                           chains=audit["chains"], reference=audit["reference"], audit_sections=audit_sections)
            status = "complete"
    except Exception:
        payload = dict(spec=spec, error=traceback.format_exc())
        log(dict(kind="error", traceback=payload["error"]))
    payload.update(profile=profile.close(), status=status, machine=machine())
    output = result_path if status == "complete" else directory / "failure.json"
    atomic_json(output, payload)
    return str(output), status


def rollout(n, only_rep):
    pilot = read_pilot()
    group = str(n)
    reps = range(pilot["repeats"][group]) if only_rep is None else [only_rep - 1]
    if min(reps) < 0 or max(reps) >= pilot["repeats"][group]:
        raise ValueError("The replicate is outside the preregistered pilot.")
    workers = min(len(reps), pilot["jobs"][group])
    started = perf_counter()
    def launch(rep):
        directory = ROOT / f"n{n}" / f"rep-{rep + 1:02d}"
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / "result.json"
        cached = path.exists()
        with (directory / "process.log").open("a") as log:
            code = subprocess.run([sys.executable, __file__, str(n), "--worker", str(rep + 1)],
                                  stdout=log, stderr=subprocess.STDOUT).returncode
        return str(path), ("error" if code else "cached" if cached else "complete"), code

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(launch, r) for r in reps]
        results = []
        for f in as_completed(futures):
            row = f.result()
            results.append(row)
            print(*row, flush=True)
    batch = dict(n=n, workers=workers, results=results, elapsed=perf_counter() - started,
                 utc=utc_now(), machine=machine())
    with (ROOT / "batches.jsonl").open("a") as handle:
        handle.write(json.dumps(batch) + "\n")
    return not all(x[1] in ("complete", "cached") for x in results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("n", type=int, choices=(1000, 2000, 5000))
    parser.add_argument("--rep", type=int, help="Run a preregistered replicate by one-based ID.")
    parser.add_argument("--worker", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker is not None:
        path, status = run_case(args.n, args.worker - 1)
        print(path, status, flush=True)
        raise SystemExit(status == "error")
    raise SystemExit(rollout(args.n, args.rep))
