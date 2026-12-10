"""Check the completed run inventory, summary values and compiled PDF."""
import json
from pathlib import Path
import re
import subprocess

import numpy as np


def load(path):
    return json.loads(Path(path).read_text())


def selected(row):
    return row["starts"][row["selected"]]


def main():
    config = load("configs/study.json")
    expected = {(s, i, "mcem") for s in config["scenarios"]
                for i in range(config["primary_reps"] if s=="main" else config["sensitivity_reps"])}
    expected |= {("main", i, m) for i in range(config["comparison_reps"])
                 for m in ("vb","vb_tight","fixed","raw","prior")}
    records = {tuple(r[k] for k in ("scenario","replicate","method")):r
               for path in Path("results/runs").glob("*.json") if (r:=load(path))}
    assert records.keys()==expected, (expected-records.keys(), records.keys()-expected)
    data_seeds = {}
    for (scenario,rep,method), r in records.items():
        data_seeds.setdefault(rep,set()).add(r["seeds"]["data"])
        n, K, q, rank = [r["settings"][key] for key in ("n","K","q","r")]
        truth = np.array(r["true_D"])
        covariance = np.array(r["metrics"]["D"])
        assert truth.shape == (4,q,q)
        assert np.min(np.linalg.eigvalsh(truth)) > 0
        assert covariance.shape == (K,q,q)
        assert np.min(np.linalg.eigvalsh(covariance)) > -1e-10
        assert np.all(np.linalg.matrix_rank(covariance) <= rank)
        if K==4:
            assert np.sum(r["metrics"]["confusion"])==n
            assert np.sum(r["metrics"]["test"]["confusion"])==config["test_n"]
        else:
            assert "accuracy" not in r["metrics"]
        if "starts" in r:
            assert len(r["starts"])==config["starts"]
            assert int(np.argmax([s["likelihood"] for s in r["starts"]]))==r["selected"]
            assert all(it["sample_gain"] >= 0 for fit in r["starts"] for it in fit["history"])
        if method=="mcem":
            assert all(np.sum(r[k]["confusion"])==n for k in ("oracle_full","oracle_rank"))
    assert all(len(v)==1 for v in data_seeds.values())
    assert len({next(iter(v)) for v in data_seeds.values()}) == len(data_seeds)

    primary = [r for (s,_,m),r in records.items() if s=="main" and m=="mcem"]
    summary = load("results/summary.json")
    macros = Path("slides/generated/stats.tex").read_text()
    text = subprocess.check_output(["pdftotext","slides/main.pdf","-"],text=True)
    for k in ("metrics","oracle_full","oracle_rank"):
        for metric in ("ari","fixed","covariance","brier","accuracy"):
            value = np.mean([r[k][metric] for r in primary])
            assert np.isclose(value,summary[k][metric]["mean"])
    assert str(len(primary)) in text
    assert f'\\newcommand{{\\MainN}}{{{len(primary)}}}' in macros
    converged = sum(selected(r)["converged"] for r in primary)
    assert f'\\newcommand{{\\FitConverged}}{{{converged}}}' in macros
    assert f'{summary["metrics"]["ari"]["mean"]:.3f}' in text
    assert sum(summary["selected_status"].values())==len(primary)
    assert all(Path(f"results/continuation-{i:02d}.json").exists() for i in range(3))
    assert set(summary["comparison"]) == {"mcem","vb","vb_tight","fixed","raw","prior"}
    assert all(summary["sensitivity"][s]["n"]==config["sensitivity_reps"]
               for s in config["scenarios"])
    assert not list(Path("logs").glob("*-failure.json"))
    log = Path("slides/main.log")
    s = (log if log.exists() else Path("logs/beamer-final.log")).read_text()
    assert not re.search(r"Overfull|Undefined control sequence|(?:Citation|Reference).*undefined|Warning:",s)
    pdfinfo = subprocess.check_output(["pdfinfo","slides/main.pdf"],text=True)
    pages = int(re.search(r"^Pages:\s+(\d+)",pdfinfo,re.M)[1])
    assert all(x.strip() for x in text.split("\f")[:pages])
    print(f"{len(records)} completed formal jobs, {len(primary)} independent primary datasets, "
          f"{converged} selected primary fits certified, {pages} PDF pages.")


if __name__=="__main__":
    main()
