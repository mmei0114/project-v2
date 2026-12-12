"""Finish terminal inventory, reports and checksum manifest on the server."""
from datetime import datetime,timezone
import sys
import time

from common import HERE, ROOT, digest, read, task_path, write

M=ROOT/"monitor"
MODULE_READY={"analysis","kmeans","sensitivity","multistart","vb","rank"}


def main():
    while True:
        time.sleep(25)
        inventory=read(ROOT/"manifest/tasks.json")
        if not inventory or not all((ROOT/"manifest"/f"{m}.ready").exists() for m in MODULE_READY):
            continue
        p=read(M/"progress.json")
        if not p or p["active_workers"] or p["ready"] or p["status"] in ("DRAINING","PAUSED"):
            continue
        statuses={j["id"]:read(task_path(j)/"status.json") for j in inventory["jobs"]}
        terminals={k for k,v in statuses.items() if v}
        if not all(j["id"] in terminals or any(d in terminals and not statuses[d]["gate"] for d in j["needs"])
                   for j in inventory["jobs"]):
            continue
        if len(terminals)<len(statuses):
            # The scheduler cannot claim these dependent tasks. Stops only the already idle service.
            (M/"STOP").touch()
            for j in inventory["jobs"]:
                if j["id"] in terminals:
                    continue
                path=task_path(j)
                path.mkdir(exist_ok=True)
                write(path/"status.json",dict(job=j,state="blocked",gate=False,
                                            reason="Numerical preflight prerequisite did not pass.",
                                            causes=[d for d in j["needs"] if d in terminals and not statuses[d]["gate"]]))
            for _ in range(20):
                latest=read(M/"progress.json")
                if latest["status"]=="PAUSED":
                    break
                time.sleep(2)
            else:
                raise RuntimeError("Idle scheduler did not finish.")
        normalized=0
        for j in inventory["jobs"]:
            original=statuses[j["id"]]
            if not original or original.get("exit_code")!=76 or original["state"]!="error":
                continue
            path=task_path(j)
            block=read(path/"preflight-block.json")
            if not block:
                continue
            write(path/"legacy-scheduler-status.json",original)
            write(path/"status.json",original|dict(state="blocked",reason=block["reason"],
                causes=[block["parent"]],failed=block["failed"]))
            normalized+=1
        import report
        report.main()
        items=(ROOT/f for f in ("tasks","reports","figures","beamer-ready","environment","manifest","summaries","config","code_snapshot"))
        checks=ROOT/"manifest/final.sha256"
        tmp=checks.with_suffix(".tmp")
        lines=[]
        for directory in items:
            for f in sorted(directory.rglob("*")):
                if f.is_file() and f.name not in ("final.sha256","final.tmp"):
                    lines.append(f"{digest(f)}  {f.relative_to(ROOT)}\n")
        tmp.write_text("".join(lines))
        tmp.replace(checks)
        p=read(M/"progress.json")
        ended=datetime.now(timezone.utc).isoformat(timespec="seconds")
        inventory_states=report.read(ROOT/"summaries/extension-analysis.json")["counts"]
        blocked=[j["id"] for j in inventory["jobs"] if report.read(task_path(j)/"status.json")["state"]=="blocked"]
        errors=inventory_states.get("error",0)
        write(M/"progress.json",p|dict(status="FINISHED",updated=ended,inventory=inventory_states,
              pending=0,blocked=blocked,errors=errors,estimated_remaining_known_hours=0,unmeasured_modules=[]))
        progress_fields={"Status:":"FINISHED","Last updated:":ended,"Blocked tasks:":str(len(blocked)),
               "Pending tasks:":"0","Computational errors:":str(errors),"Estimated remaining:":"0 hours"}
        old="\n".join(next((f"{k} {v}" for k,v in progress_fields.items() if row.startswith(k)),row)
                      for row in (M/"progress.log").read_text().splitlines())
        q=M/"progress.tmp"
        q.write_text(old+f"\nFinal inventory: {inventory_states}\n")
        q.replace(M/"progress.log")
        with (M/"events.log").open("a") as f:
            if normalized:
                f.write(f"[{ended}] PREFLIGHT_BLOCKS {normalized} count jobs classified as blocked after intake, no fits started\n")
            f.write(f"[{ended}] FINAL_MANIFEST {len(lines)} files {inventory_states}\n")
        break


if __name__=="__main__":
    main()
