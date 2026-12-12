"""Frozen archive, paired designs, and atomic extension artifacts."""
from importlib.util import module_from_spec, spec_from_file_location
import hashlib
import json
import os
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = Path("results/period3-final-extension")
MAIN = Path("results/period3-final-1000")
CONF = HERE/"protocol.json"


def load(name, file):
    spec = spec_from_file_location(name, file)
    mod = module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def read(p):
    return Path(p).exists() and json.loads(Path(p).read_text())


def write(p, data):
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(f".{p.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False)+"\n")
    tmp.replace(p)


def digest(p):
    with Path(p).open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def npz(p, **arrays):
    temp = p.with_name(f".{p.name}.{os.getpid()}.npz")
    np.savez_compressed(temp, **arrays)
    temp.replace(p)


def source(rep):
    return MAIN/"replications"/f"replication_{rep:04d}"


def task_path(job):
    return ROOT/"tasks"/job["id"]


def prepare():
    manifest = MAIN/"manifest/server-release.sha256"
    actual = []
    for line in manifest.read_text().splitlines():
        h, rel = line.split("  ",1)
        if rel=="./README.md":
            rel="./reports/server-readme-snapshot.md"
        if rel.endswith(".lock") or rel.startswith("./monitor/replication_"):
            continue
        if digest(MAIN/rel)!=h:
            raise ValueError(f"Frozen upload differs: {rel}")
        actual.append(rel)
    for i in range(1,101):
        if not (source(i)/"COMPLETE.json").is_file():
            raise ValueError(f"Missing primary calibration row {i}")
    cfg=read(CONF)
    order=np.random.default_rng(cfg["selection_seed"]).permutation(np.arange(1,101)).tolist()
    jobs=[]
    def add(family, rep=0, tag="", prereq=()):
        n=len(jobs)
        jid=family+(f"-{tag}" if tag else "")+(f"-{rep:04d}" if rep else "")
        # Non-overlapping blocks above the original 32-bit seed space are usable by PCG.
        # K-means and frozen optimizer accept uint32, so reserve globally unused blocks.
        jobs.append(dict(id=jid,module=family,rep=rep,tag=tag,needs=list(prereq),ordinal=n))
        return jid

    add("analysis")
    for i in range(1,101):
        add("kmeans",i)
    for s in ("K2","K3","K5","n200","n800","gamma05","T25","irregular","variance05","variance2","poisson","nb"):
        gate=add("sensitivity",order[0],s)
        for i in order[1:10]:
            add("sensitivity",i,s,[gate] if s in ("poisson","nb","K2","K3","K5") else [])
    pilot=[add("vb",i,"default") for i in order[:5]]
    for i in order[5:50]:
        add("vb",i,"default",pilot)
    for i in order[:10]:
        add("vb",i,"prior035",pilot)
    for i in order[:5]:
        for start in range(1,5):
            add("multistart",i,str(start))
    for rank in (2,6,8):
        for i in order[:10]:
            add("rank",i,str(rank))
    size=131072
    original=read(MAIN/"manifest/seeds.json")
    keys=("data_seed","test_seed","init_seed","fit_seed","train_integration_seed","test_integration_seed")
    used={int(row[k])//size for row in original for k in keys}
    avail=np.array(sorted(set(range(256,2**32//size))-used))
    rng=np.random.default_rng(cfg["stream_entropy"])
    for job,b in zip(jobs,rng.choice(avail,(len(jobs),6),replace=False)):
        job["seeds"]=dict(zip(("init","fit","synthetic","subset","train","test"),(int(x)*size for x in b)))
    frozen=dict(config_sha256=digest(CONF),archive_manifest_sha256=digest(manifest),verified_source_files=len(actual),
                permutation=order,S5=order[:5],S10=order[:10],S50=order[:50],jobs=jobs)
    path=ROOT/"manifest/tasks.json"
    if path.exists() and read(path)!=frozen:
        raise ValueError("Existing task manifest differs.")
    write(path,frozen)
