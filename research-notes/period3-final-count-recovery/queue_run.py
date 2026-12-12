"""Dependency-driven count recovery queue with separate family gates."""
from collections import deque
import json
from datetime import datetime, timezone
import fcntl
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path("results/period3-final-count-recovery")
MON=ROOT/"monitor"
HERE=Path(__file__).resolve().parent
FAMILIES=("poisson","nb")


def load(path):
    return json.loads(path.read_text()) if path.exists() else None


def write(path, data):
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data,indent=2)+"\n")
    tmp.replace(path)


def event(text):
    with (MON/"events.log").open("a") as stream:
        stream.write(f"{datetime.now(timezone.utc).isoformat(timespec='seconds')} {text}\n")


def key(job):
    return f"{job[0]}-{job[1]:04d}"


def run():
    inventory=load(Path("results/period3-final-extension/manifest/tasks.json"))
    ids=inventory["S10"]
    config=load(ROOT/"config/protocol.json")
    first,second=config["pilot_ids"]
    selected=tuple(sys.argv[1:]) or FAMILIES
    name="queue.json" if selected==FAMILIES else "queue-"+selected[0]+".json"
    ready=deque((family,first) for family in selected)
    states={}
    active={}
    budget=10
    case_root=ROOT/"cases"
    case_root.mkdir(exist_ok=True)
    for f in selected:
        evidence=load(ROOT/"diagnostics"/f"{f}-local-extended.json")
        if not evidence or evidence["initial"]["comparisons"]["curvature"]["residual"]>2e-6:
            raise RuntimeError(f"{f} did not pass the fixed local M-step check.")
    while ready or active:
        for j,(p,started) in list(active.items()):
            if p.poll() is None:
                continue
            del active[j]
            folder=case_root/key(j)
            out=load(folder/"status.json") or dict(state="error",passed=False,exit=p.returncode)
            states[key(j)]=out
            event(f"{key(j)} exit={p.returncode} state={out['state']} gate={out.get('passed')}")
            f,r=j
            if r==first and out.get("passed"):
                ready.append((f,second))
            if r==second and out.get("passed"):
                ready.extend((f,i) for i in ids if i not in (first,second))
            if out["state"]=="error" or (r not in (first,second) and
                 any(not v["passed"] for v in (load(folder/"result.json") or {}).get("oracles",{}).values())):
                ready=deque(other for other in ready if other[0]!=f)
        while ready and len(active)<budget:
            j=ready.popleft()
            folder=case_root/key(j)
            folder.mkdir(exist_ok=True)
            with (folder/"worker.log").open("ab",buffering=0) as f:
                process=subprocess.Popen([sys.executable,str(HERE/"pilot.py"),j[0],str(j[1])],stdout=f,stderr=f)
            active[j]=process,time.monotonic()
            event(f"{key(j)} started PID {process.pid}")
        live={key(j):dict(pid=p.pid,seconds=round(time.monotonic()-started),
                          phase=(load(case_root/key(j)/"phase.json") or {}).get("phase","starting"))
              for j,(p,started) in active.items()}
        info=dict(state="RUNNING",completed=states,ready=list(map(key,ready)),active=live)
        write(MON/name,info)
        display=[]
        for family in selected:
            admitted=bool(states.get(key((family,second)),{}).get("passed"))
            cases=[s for k,s in states.items() if k.startswith(family) and s["state"]=="completed"]
            reported=len(cases) if admitted else sum(s.get("passed",False) for s in cases)
            display.append(f"{family} formal completed {reported} / 10; full preflights completed {min(len(cases),2)} / 2")
        display.extend([f"Assigned workers: {len(active)}", f"Ready: {len(ready)}",
                        *(f"{name} {row['phase']} elapsed {row['seconds']}s" for name,row in live.items()),
                        "Review: preliminary Markdown available; final recovery report pending"])
        stage="stage.txt" if selected==FAMILIES else "stage-"+selected[0]+".txt"
        temp=MON/(stage+".tmp")
        temp.write_text("\n".join(display)+"\n")
        temp.replace(MON/stage)
        if active or ready:
            time.sleep(5)
    for family in selected:
        for i in ids:
            j=family,i
            if key(j) not in states:
                states[key(j)]=dict(state="blocked",reason="Response-family preflight or active numerical gate did not pass.")
    write(MON/name,dict(state="FINISHED",completed=states,ready=[],active={}))
    event("Count validation queue finished")


if __name__=="__main__":
    with (MON/("queue.lock" if len(sys.argv)==1 else f"queue-{sys.argv[1]}.lock")).open("w") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run()
