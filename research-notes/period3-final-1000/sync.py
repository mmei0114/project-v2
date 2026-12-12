"""Pull only completed cases, verify exact SHA-256, and maintain a local progress mirror."""
import argparse
from datetime import datetime,timezone
import fcntl
import json
from math import isclose
from pathlib import Path
import shlex
import subprocess
import time

ROOT=Path("results/period3-final-1000")
SERVER="root@px2-jcy.matpool.com"
PROJ="/root/period3-final-project"
REMOTE=f"{PROJ}/{ROOT}"
PORT=29282


def hashfile(p):
    with p.open("rb") as f:
        import hashlib
        return hashlib.file_digest(f,"sha256").hexdigest()


def call(ssh,args,**kw):
    return subprocess.run(ssh+[SERVER,*args],check=True,**kw)


def verify(folder,expected):
    if "sha256" in expected:
        for rel,checksum in expected["sha256"].items():
            p=folder/rel
            if not p.is_file() or hashfile(p)!=checksum:
                raise ValueError(f"Checksum problem: {p}")
    else:
        with (folder/"TERMINAL_ERROR.json").open() as f:
            if json.load(f)!=expected:
                raise ValueError(f"Partial terminal record: {folder}")


def equivalent(a,b):
    if isinstance(a,dict) and isinstance(b,dict):
        return a.keys()==b.keys() and all(equivalent(a[k],b[k]) for k in a)
    if isinstance(a,list) and isinstance(b,list):
        return len(a)==len(b) and all(equivalent(x,y) for x,y in zip(a,b))
    if isinstance(a,float) and isinstance(b,float):
        return isclose(a,b,rel_tol=1e-11,abs_tol=1e-12)
    return a==b


def pull(socket,loop):
    ssh=["ssh","-p",str(PORT),"-o","BatchMode=yes","-o","ConnectTimeout=8",
         "-o","ServerAliveInterval=10","-o","ServerAliveCountMax=3"]
    if socket:
        ssh+=["-S",socket]
    rsync=["rsync","-a","--partial","--timeout=90","-e",shlex.join(ssh)]
    marker_path=ROOT/"monitor/local-verified.json"
    verified=json.loads(marker_path.read_text()) if marker_path.is_file() else {}
    last_batch=0.
    observed=-1
    while True:
        try:
            src=f"{SERVER}:{REMOTE}"
            mon=ROOT/"monitor"
            call(ssh,[f"cat {REMOTE}/monitor/progress.json"],stdout=subprocess.PIPE)
            subprocess.run(rsync+[f"{src}/monitor/progress.log",f"{src}/monitor/progress.json",
                                  f"{src}/monitor/workers.json",str(mon)+"/"],check=True)
            status=json.loads((mon/"progress.json").read_text())
            total=status["completed"]+status["terminal_errors"]
            milestones=(20,100,250,500,750,1000)
            stage=next((i for i in milestones if observed<i<=total),None)
            final=status["status"]=="FINISHED ON SERVER"
            now=time.monotonic()
            if not loop or stage or now-last_batch>=600 or final:
                result=call(ssh,[f"cd {REMOTE} && find replications -name COMPLETE.json -o -name TERMINAL_ERROR.json"],
                            text=True,stdout=subprocess.PIPE).stdout.splitlines()
                complete={str(Path(p).parent):p for p in result}
                remaining=sorted(set(complete)-set(verified))
                if remaining:
                    files="".join(f"{p}/\n" for p in remaining)
                    subprocess.run(rsync+["-r","--files-from=-",f"{src}/",str(ROOT)+"/"],input=files,text=True,check=True)
                    for rel in remaining:
                        marker=ROOT/complete[rel]
                        expected=json.loads(marker.read_text())
                        verify(ROOT/rel,expected)
                        verified[rel]=hashfile(marker)
                    tmp=marker_path.with_suffix(".tmp")
                    tmp.write_text(json.dumps(verified,indent=2)+"\n")
                    tmp.replace(marker_path)
                bits=["benchmark/","environment/","config/","manifest/","truth/","reports/","figures/","summaries/","code_snapshot/"]
                if final:
                    bits.append("checkpoints/")
                # Pull using path-relative transfer to preserve directories of the same base name.
                subprocess.run(rsync+["-R",*(f"{src}/./{s}" for s in bits),str(ROOT)+"/"],check=True)
                subprocess.run(rsync+[f"{src}/monitor/events.log",f"{src}/monitor/failures.log",
                                      f"{src}/monitor/resource_usage.csv",str(mon)+"/"],check=True)
                summary=dict(utc=datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),verified=len(verified))
                call(ssh,[f"cd {REMOTE}/monitor && cat > local-sync.tmp && mv local-sync.tmp local-sync.json"],
                     input=json.dumps(summary),text=True)
                last_batch=now
                observed=total
                if final and len(verified)==1000:
                    if len({p.split("_")[-1] for p in verified})!=1000:
                        raise ValueError("Final replication ID inventory is incomplete.")
                    for rel in verified:
                        name=complete[rel]
                        marker=ROOT/name
                        if hashfile(marker)!=verified[rel]:
                            raise ValueError(f"Final marker changed: {marker}")
                        verify(ROOT/rel,json.loads(marker.read_text()))
                    for line in (ROOT/"manifest/final.sha256").read_text().splitlines():
                        checksum,rel=line.split("  ",1)
                        local=ROOT/rel
                        if not local.is_file() or hashfile(local)!=checksum:
                            raise ValueError(f"Final archive checksum mismatch: {local}")
                    archive=ROOT/"summaries/summary.json"
                    local_summary=ROOT/"summaries/local-rebuild.json"
                    subprocess.run([__import__("sys").executable,str(Path(__file__).with_name("summarize.py")),
                                    "--verify-summary",str(local_summary)],check=True)
                    if not equivalent(json.loads(archive.read_text()),json.loads(local_summary.read_text())):
                        raise ValueError("Local and server statistical estimates differ.")
                    print("Verified and rebuilt all 1000 terminal states locally",flush=True)
                    return
            if not loop:
                return
        except (subprocess.CalledProcessError,OSError,ValueError) as e:
            print(f"{datetime.now(timezone.utc).isoformat()} sync: {e}",flush=True)
            if not loop:
                raise
        time.sleep(50)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--socket")
    p.add_argument("--loop",action="store_true")
    args=p.parse_args()
    with (ROOT/"monitor/sync.lock").open("a") as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        pull(args.socket,args.loop)


if __name__=="__main__":
    main()
