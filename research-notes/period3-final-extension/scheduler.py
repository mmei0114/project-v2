"""Work-conserving orchestration. Cases become available when their code and gates exist."""
from collections import Counter
import csv
from datetime import datetime, timezone
import fcntl
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time

import psutil

from common import CONF,HERE,ROOT,digest,prepare,read,task_path,write

MON=ROOT/"monitor"
GB=1024**3
RUNNERS={"analysis":"analysis.py","kmeans":"baseline.py","sensitivity":"mle.py","multistart":"mle.py","rank":"rank.py","vb":"bayes.py"}
LIMITS={"sensitivity":120,"multistart":20,"vb":60,"kmeans":100,"rank":30,"analysis":1}


def utc():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def linux(path,default):
    try:
        return int(Path(path).read_text())
    except (OSError,ValueError):
        return default


def event(kind,job="",detail=""):
    line=f"[{utc()}] {kind} {job} {detail}\n"
    with (MON/"events.log").open("a",buffering=1) as f:
        f.write(line)
    if kind in ("ERROR","BLOCKED"):
        with (MON/"failures.log").open("a",buffering=1) as f:
            f.write(line)


def main():
    with (MON/"scheduler.lock").open("a") as lock:
        try:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            return
        run()


def run():
    prepare()
    config=read(CONF)
    manifest=read(ROOT/"manifest/tasks.json")
    jobs=manifest["jobs"]
    pool={}
    state={}
    needed={j["id"]:j for j in jobs}
    for j in jobs:
        p=task_path(j)
        mark=read(p/"status.json")
        if mark:
            if mark["job"]!=j:
                raise ValueError(f"Existing job metadata differs: {j['id']}")
            state[j["id"]]=mark
    boot=time.time()
    last=0
    prior_cpu=None
    history=MON/"resource_usage.csv"
    (MON/"failures.log").touch(exist_ok=True)

    def expected_ram(j):
        if j["module"]=="sensitivity" and j["tag"]=="n800":
            return 3.3*GB
        if j["module"]=="sensitivity" and j["tag"] in ("K5","poisson","nb"):
            return 2.4*GB
        return (1.8 if j["module"] in ("sensitivity","multistart","vb") else .45)*GB

    def available(j):
        return ((HERE/RUNNERS[j["module"]]).is_file()
                and (ROOT/"manifest"/f'{j["module"]}.ready').is_file())

    def deps_ok(j):
        return all(state.get(d,{}).get("gate",False) for d in j["needs"])

    def priority(j):
        m,s=j["module"],j["tag"]
        if m in ("analysis","kmeans"): return 0
        if m=="vb" and not j["needs"]: return 1
        if m=="sensitivity" and not j["needs"] and s in ("poisson","nb","K2","K3","K5"): return 2
        if m=="multistart": return 3
        if m=="sensitivity": return 3
        if m=="vb": return 4
        return 5

    def snapshot(label, mem, usage, cpus, cpu):
        done=Counter(needed[k]["module"] for k,v in state.items() if v["state"]=="complete")
        scenarios=Counter(needed[k]["tag"] for k,v in state.items() if needed[k]["module"]=="sensitivity" and v["state"]=="complete")
        ready=[j for j in jobs if j["id"] not in state and j["id"] not in pool and available(j) and deps_ok(j)]
        blocked=[j["id"] for j in jobs if j["id"] not in state and j["id"] not in pool
                 and (not available(j) or any(d in state and not state[d]["gate"] for d in j["needs"]))]
        errors=sum(v["state"]=="error" for v in state.values())
        cert=Counter(str(v.get("certified")) for v in state.values() if v.get("certified") is not None)
        times={}
        for k,v in state.items():
            if v["state"]=="complete":
                j=needed[k]
                group=j["module"]+("/"+j["tag"] if j["module"] in ("sensitivity","rank","vb") else "")
                times.setdefault(group,[]).append(v["seconds"])
        now=time.time()
        recent=Counter(needed[k]["module"] for k,v in state.items() if v["state"]=="complete" and now-v["ended"]<=3600)
        work=0.
        unknown=set()
        for j in jobs:
            if j["id"] not in state:
                group=j["module"]+("/"+j["tag"] if j["module"] in ("sensitivity","rank","vb") else "")
                if group not in times:
                    unknown.add(group)
                else:
                    work+=sum(times[group])/len(times[group])
        workers={k:dict(pid=p.pid,elapsed_seconds=now-st) for k,(p,st) in pool.items()}
        summary=dict(status=label,updated=utc(),completed=done,scenarios=scenarios,active_workers=len(pool),
                    ready=len(ready),blocked=blocked,pending=len(jobs)-len(state)-len(pool),errors=errors,
                    certified=cert["True"],uncertified=cert["False"],cpu_percent=cpu,allocated_cpus=cpus,
                    memory_used=usage,memory_limit=mem,elapsed_seconds=now-boot,recent_completions=recent,
                    estimated_remaining_known_hours=work/cpus/3600,unmeasured_modules=sorted(unknown),
                    last_local_sync=read(MON/"local-sync.json") or None)
        write(MON/"progress.json",summary)
        write(MON/"workers.json",workers)
        lines=["FINAL PROJECT — REMAINING EXPERIMENTS","",f"Status: {label}",f"Last updated: {summary['updated']}",
               f"MLE total: {done['sensitivity']+done['multistart']} / 140"]
        lines.extend(f"{m}: {done[m]} / {n}" for m,n in LIMITS.items())
        lines+=["","Scenario progress:",*(f"  {s}: {scenarios[s]} / 10" for s in config["scenarios"]),
                "", f"Active workers: {len(pool)} / {cpus}",f"Ready tasks: {len(ready)}",
                f"Blocked tasks: {len(blocked)}",f"Pending tasks: {summary['pending']}",
                f"CPU utilization: {cpu:.1f}%",f"Memory usage: {usage/GB:.2f} / {mem/GB:.2f} GiB",
                f"Elapsed seconds: {now-boot:.0f}",f"Completions last hour: {dict(recent)}",
                f"Estimated remaining: {work/cpus/3600:.2f} hours for measured modules; unmeasured {len(unknown)}",
                f"Certification passed: {cert['True']}",f"Certification failed: {cert['False']}",
                f"Computational errors: {errors}",f"Last local sync: {summary['last_local_sync']}","",
                *(f"{k} pid={v['pid']} elapsed={v['elapsed_seconds']:.0f}s" for k,v in workers.items())]
        tmp=MON/"progress.tmp"
        tmp.write_text("\n".join(lines)+"\n")
        tmp.replace(MON/"progress.log")

    event("SCHEDULER_START",detail=digest(ROOT/"manifest/tasks.json"))
    while True:
        now=time.time()
        changed=False
        for key,(p,st) in list(pool.items()):
            code=p.poll()
            if code is None:
                continue
            del pool[key]
            job=needed[key]
            d=task_path(job)
            result=read(d/"result.json")
            block=read(d/"preflight-block.json") if code==76 else None
            if code==75:
                event("DEFER",key)
                changed=True
                continue
            terminal="blocked" if block else "complete" if code==0 and result else "error"
            mark=dict(job=job,state=terminal,exit_code=code,
                      gate=bool(result and result.get("gate",True) and not code),
                      certified=result.get("certified") if result else None,seconds=now-st,ended=now)
            if block:
                mark.update(reason=block["reason"],causes=[block["parent"]],failed=block["failed"])
            if mark["state"]=="complete":
                mark["sha256"]={str(f.relative_to(d)):digest(f) for f in sorted(d.rglob("*"))
                                if f.is_file() and f.name!="status.json" and not f.name.endswith(".tmp")}
            write(d/"status.json",mark)
            state[key]=mark
            event(mark["state"].upper(),key,f"exit={code} gate={mark['gate']}")
            changed=True
        used=linux("/sys/fs/cgroup/memory/memory.usage_in_bytes",psutil.virtual_memory().used)
        cap=min(linux("/sys/fs/cgroup/memory/memory.limit_in_bytes",1<<60),psutil.virtual_memory().total)
        cpus=min(config["workers"],len(psutil.Process().cpu_affinity()))
        acct=linux("/sys/fs/cgroup/cpuacct/cpuacct.usage",0)
        if prior_cpu and now>prior_cpu[0]:
            cpu=max(0.,100*(acct-prior_cpu[1])/((now-prior_cpu[0])*cpus*1e9))
        else:
            cpu=0.
        prior_cpu=(now,acct)
        stopping=(MON/"STOP").exists()
        ready=sorted((j for j in jobs if j["id"] not in state and j["id"] not in pool and available(j) and deps_ok(j)),
                     key=priority)
        budget=cap-config["reserve_gib"]*GB
        allocated=sum(expected_ram(needed[k]) for k in pool)
        for job in ready:
            ask=expected_ram(job)
            if stopping or len(pool)>=cpus or shutil.disk_usage(ROOT).free<3*GB:
                break
            if max(allocated,used)+ask>budget:
                continue
            d=task_path(job)
            d.mkdir(parents=True,exist_ok=True)
            write(d/"job.json",job)
            with (d/"worker.log").open("ab",buffering=0) as f:
                p=subprocess.Popen(["flock","-n","-E","75",str(d/"case.lock"),sys.executable,
                                    str(HERE/RUNNERS[job["module"]]),str(d/"job.json")], stdout=f,stderr=f)
            pool[job["id"]]=(p,time.time())
            allocated+=ask
            event("START",job["id"],f"pid={p.pid}")
            changed=True
        label=("PAUSED" if stopping and not pool else "DRAINING" if stopping else
               "FINISHED" if len(state)==len(jobs) else "RUNNING" if pool else "WAITING FOR GATES")
        if changed or now-last>=20 or label in ("PAUSED","FINISHED"):
            snapshot(label,cap,used,cpus,cpu)
            exists=history.is_file()
            with history.open("a") as f:
                w=csv.writer(f)
                if not exists: w.writerow(("utc","workers","cpu_percent","memory_used","mem_limit","disk_free"))
                w.writerow((utc(),len(pool),cpu,used,cap,shutil.disk_usage(ROOT).free))
            last=now
        if label in ("PAUSED","FINISHED"):
            return
        time.sleep(3)


if __name__=="__main__":
    main()
