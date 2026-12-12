"""Detached, restart-safe scheduler with per-case locks and live monitoring."""
import csv
from datetime import datetime, timezone, timedelta
import fcntl
import hashlib
import json
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import time

import psutil

DIR=Path(__file__).resolve().parent
ROOT=Path("results/period3-final-1000")
MON=ROOT/"monitor"
CONFIG=json.loads((DIR/"config.json").read_text())
WORKER_PLAN=json.loads((DIR/"concurrency.json").read_text())
N=CONFIG["replications"]
CAP=WORKER_PLAN.get("dispatch_limit",N)
GIB=1024**3
ENV=ROOT/"environment"
BENCH=ROOT/"benchmark"
STAGING=ROOT/"checkpoints"


def read(path,default=None):
    return json.loads(path.read_text()) if path.is_file() else default


def replace(path,contents):
    tmp=path.with_name(path.name+".new")
    tmp.write_text(contents)
    tmp.replace(path)


def save(path,data):
    replace(path,json.dumps(data,indent=2,allow_nan=False)+"\n")


def utc(t=None):
    return datetime.fromtimestamp(time.time() if t is None else t,tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def linux_int(path,default=0):
    try:
        return int(Path(path).read_text())
    except (OSError,ValueError):
        return default


def resources():
    mem=psutil.virtual_memory()
    limit=linux_int("/sys/fs/cgroup/memory/memory.limit_in_bytes",mem.total)
    usage=linux_int("/sys/fs/cgroup/memory/memory.usage_in_bytes",mem.used)
    swap=psutil.swap_memory()
    io=psutil.disk_io_counters()
    times=psutil.cpu_times_percent()
    stat=Path("/sys/fs/cgroup/cpu/cpu.stat")
    throttled=dict(x.split() for x in stat.read_text().splitlines()).get("throttled_time",0) if stat.exists() else 0
    acct=linux_int("/sys/fs/cgroup/cpuacct/cpuacct.usage",None)
    return dict(utc=utc(),epoch=time.time(),affinity_vcpus=len(psutil.Process().cpu_affinity()),
                memory_limit=min(limit,mem.total),memory_used=usage,swap=swap.used,
                disk_available=shutil.disk_usage(ROOT).free,host_cpu_percent=max(0.,100-times.idle),
                host_cpu_steal_percent=getattr(times,"steal",0.),throttled_ns=int(throttled),cgroup_cpu_ns=acct,
                disk_read_bytes=io.read_bytes if io else None,disk_write_bytes=io.write_bytes if io else None)


def folder(rep):
    return ROOT/"replications"/f"replication_{rep:04d}"


def ident(rep):
    return f"replication_{rep:04d}"


class Scheduler:
    def __init__(self):
        self.begin=float(read(MON/"started.json",time.time()))
        save(MON/"started.json",self.begin)
        self.done={}
        self.terminal={}
        self.active={}
        self.known={}
        self.phase="STARTING"
        self.graceful=False
        self.recent=[]
        self.last_sample=0
        self.previous_resource=None
        self.last_id=None
        self.peak_worker_estimate=int(1.85*GIB)
        for p in (ROOT/"replications").glob("replication_*"):
            rep=int(p.name.rsplit("_",1)[1])
            final=read(p/"COMPLETE.json")
            terminal=read(p/"TERMINAL_ERROR.json")
            if final:
                self.done[rep]=final
                self.last_id=max((self.last_id,rep),key=lambda r:(folder(r)/"COMPLETE.json").stat().st_mtime) if self.last_id else rep
            elif terminal:
                self.terminal[rep]=terminal
        for filename in ("events.log","failures.log"):
            (MON/filename).touch(exist_ok=True)
        self.sample=resources()

    def event(self,kind,rep=None,detail=""):
        line=f"[{utc()}] {kind}"+(f" {ident(rep)}" if rep else "")+(f" {detail}" if detail else "")
        with (MON/"events.log").open("a",buffering=1) as stream:
            stream.write(line+"\n")
        if "ERROR" in kind or kind in ("CERTIFICATION_FAIL","ORACLE_PRECISION_FAIL","INFRASTRUCTURE_RETRY"):
            with (MON/"failures.log").open("a",buffering=1) as stream:
                stream.write(line+"\n")

    def snapshot(self):
        now=time.time()
        if now-self.last_sample>=CONFIG["profile_seconds"]:
            r=resources()
            prev=self.previous_resource
            if prev and r["cgroup_cpu_ns"] is not None and prev["cgroup_cpu_ns"] is not None:
                r["instance_cpu_percent"]=100e-9*(r["cgroup_cpu_ns"]-prev["cgroup_cpu_ns"])/(r["epoch"]-prev["epoch"])/r["affinity_vcpus"]
            else:
                r["instance_cpu_percent"]=None
            self.previous_resource=r
            self.sample=r
            file=MON/"resource_usage.csv"
            header=not file.exists()
            with file.open("a") as f:
                w=csv.DictWriter(f,fieldnames=list(r)+["workers","phase"])
                if header:
                    w.writeheader()
                w.writerow(r|{"workers":len(self.active),"phase":self.phase})
            self.last_sample=now
        workers={}
        for rep,(process,_,started) in self.active.items():
            status="queued inside per-case lock"
            p=folder(rep)
            if not (p/"fit.json").exists():
                progress=p/"iterations.jsonl"
                if progress.is_file():
                    with progress.open("rb") as f:
                        f.seek(max(0,progress.stat().st_size-32768))
                        for line in reversed(f.read().splitlines()):
                            try:
                                e=json.loads(line)
                                status=f'{e.get("phase","MLE certification")}: {e.get("kind","")} {e.get("iteration","")}'.strip()
                                break
                            except ValueError:
                                continue
            else:
                status="Oracle / archive"
            workers[str(rep)]=dict(pid=process.pid,elapsed=int(now-started),phase=status)
        checks={}
        for rep in set(self.active)|set(self.done):
            if rep in self.done:
                checks[rep]=(True,True,True,True,True)
            else:
                p=folder(rep)
                checks[rep]=((p/"fit.json").exists(),*( (p/f"test-{m}-checkpoint.json").exists() for m in ("full","pca") ),
                             (p/"oracle.json").exists(),(p/"oracle.json").exists())
        certified=sum(x["mle_certified"] for x in self.done.values())
        certified+=sum(bool(read(folder(r)/"fit.json",{}).get("certificate",{}).get("certified")) for r in self.active)
        m=len(self.done)
        hours=max(1,now-self.begin)/3600
        recent_start=max(self.begin,now-3600)
        recent=sum((folder(r)/"COMPLETE.json").stat().st_mtime>=recent_start for r in self.done)
        trend=3600*recent/max(1,now-recent_start)
        pending=N-m-len(self.active)-len(self.terminal)
        deferred=N-CAP
        stage_remaining=max(0,CAP-m-len(self.terminal))
        eta=stage_remaining*3600/trend if recent>=3 and trend>0 else None
        sync=read(MON/"local-sync.json",{})
        r=self.sample
        c=[sum(x[j] for x in checks.values()) for j in range(5)]
        details=dict(status=self.phase,updated=utc(now),allocated_cpu=r["affinity_vcpus"],allocated_memory=r["memory_limit"],
                     total=N,dispatch_limit=CAP,completed=m,running=len(workers),pending=pending,
                     deferred=deferred,terminal_errors=len(self.terminal),
                     mle_outputs=c[0],certified=certified,uncertified=c[0]-certified,full_oracle=c[1],
                     pca_oracle=c[2],marginal_oracle=c[3],random_effects_oracle=c[4],
                     elapsed_seconds=now-self.begin,throughput=m/hours,recent_throughput=trend,
                     eta_seconds=eta,finish=utc(now+eta) if eta is not None else None,
                     resources=r,last_completed=ident(self.last_id) if self.last_id else None,
                     last_completion=utc((folder(self.last_id)/"COMPLETE.json").stat().st_mtime) if self.last_id else None,
                     local_sync=sync,active=workers)
        save(MON/"workers.json",workers)
        save(MON/"progress.json",details)
        count=int(48*m/N)
        cpu=r.get("instance_cpu_percent")
        fields=[
            ("Status",self.phase),("Last updated",utc(now)),("Server","AMD EPYC 7K62"),
            ("Allocated CPU",f'{r["affinity_vcpus"]} vCPU'),("Allocated memory",f'{r["memory_limit"]/GIB:.1f} GiB'),
            ("Active workers",len(workers)),("",f'[{("="*count).ljust(48,"-")}] {100*m/N:.2f}%'),
            ("Completed",f"{m}/{N}"),("Running",len(workers)),("Pending",pending),("Terminal errors",len(self.terminal)),
            ("Dispatch limit",CAP),("Deferred beyond limit",deferred),
            ("MLE outputs",c[0]),("MLE certified",certified),("MLE not certified",c[0]-certified),
            ("Certification rate",f"{100*certified/c[0]:.2f}%" if c[0] else "—"),
            ("Full Oracle done",c[1]),("PCA Oracle done",c[2]),("Marginal-only done",c[3]),("Random Effects done",c[4]),
            ("Elapsed",str(timedelta(seconds=int(hours*3600)))),
            ("Throughput",f"{m/hours:.2f}/hour"),("Recent throughput",f"{trend:.2f}/hour"),
            ("Estimated remaining",str(timedelta(seconds=int(eta))) if eta is not None else "estimating"),
            ("Estimated finish",details["finish"] or "estimating"),
            ("CPU utilization",f"{cpu:.1f}%" if cpu is not None else "measuring"),
            ("CPU steal (host)",f'{r["host_cpu_steal_percent"]:.1f}%'),
            ("Memory usage",f'{r["memory_used"]/GIB:.2f}/{r["memory_limit"]/GIB:.1f} GiB'),
            ("Swap usage",f'{r["swap"]/GIB:.2f} GiB'),("Disk available",f'{r["disk_available"]/GIB:.2f} GiB'),
            ("Last completed",details["last_completed"] or "—"),("Last completion",details["last_completion"] or "—"),
            ("Last local sync",sync.get("utc","—")),("Local verified",sync.get("verified",0))]
        lines=["="*62," PERIOD-3 FINAL MONTE CARLO SIMULATION","="*62]
        lines += [f"{label:21} : {value}" if label else str(value) for label,value in fields]
        lines += ["","Active replication IDs"]+[f'  {ident(int(rep))}    {w["phase"]}    {w["elapsed"]}s' for rep,w in workers.items()]
        replace(MON/"progress.log","\n".join(lines+["="*62])+"\n")

    def stopping(self):
        return self.graceful or (MON/"STOP").exists()

    def start(self,rep):
        p=folder(rep)
        p.mkdir(exist_ok=True)
        logfile=(MON/f"{ident(rep)}.worker.log").open("ab",buffering=0)
        state=read(STAGING/f"{ident(rep)}.json",{})
        save(STAGING/f"{ident(rep)}.json",dict(attempt=state.get("attempt",0)+1,started=utc()))
        process=subprocess.Popen(["flock",str(STAGING/f"{ident(rep)}.lock"),sys.executable,str(DIR/"worker.py"),"rep",str(rep)],
                                  stdout=logfile,stderr=logfile)
        logfile.close()
        self.active[rep]=(process,state.get("attempt",0)+1,time.time())
        self.event("START",rep,f"pid={process.pid}")
        self.snapshot()

    def poll(self):
        retry=[]
        for rep,(process,attempt,started) in list(self.active.items()):
            p=folder(rep)
            known=self.known.setdefault(rep,set())
            for key,file in (("MLE_DONE","fit.json"),("FULL_ORACLE_DONE","test-full-checkpoint.json"),
                             ("PCA_ORACLE_DONE","test-pca-checkpoint.json"),("MARGINAL_AND_LATENT_DONE","oracle.json")):
                if key not in known and (p/file).is_file():
                    self.event(key,rep)
                    known.add(key)
                    if key=="MLE_DONE":
                        cert=read(p/file)["certificate"]
                        bad=[k for k,v in cert["criteria"].items() if not v]
                        self.event("CERTIFICATION_PASS" if cert["certified"] else "CERTIFICATION_FAIL",rep,",".join(bad))
            code=process.poll()
            if code is None:
                continue
            self.active.pop(rep)
            final=read(p/"COMPLETE.json")
            if final:
                self.done[rep]=final
                self.last_id=rep
                if final["oracle_issue"]:
                    self.event("ORACLE_PRECISION_FAIL",rep,final["oracle_issue"])
                self.event("COMPLETE",rep,f"completed={len(self.done)}/{N}")
                self.mark_milestones()
            else:
                log=MON/f"{ident(rep)}.worker.log"
                with log.open("rb") as f:
                    f.seek(max(0,log.stat().st_size-8192))
                    detail=f.read().decode(errors="replace").strip().splitlines()
                reason=detail[-1][:320] if detail else "process ended without output"
                self.event("WORKER_ERROR",rep,f"exit={code} {reason}")
                infra=code in (125,137,143,-9,-15) or bool(re.search(r"MemoryError|No space left|Input/output error",reason))
                if infra and attempt<3:
                    retry.append(rep)
                    self.event("INFRASTRUCTURE_RETRY",rep,f"attempt={attempt+1}")
                else:
                    err=dict(rep=rep,code=code,reason=reason,attempt=attempt,infrastructure=infra,utc=utc())
                    save(p/"TERMINAL_ERROR.json",err)
                    self.terminal[rep]=err
            self.snapshot()
        return retry

    def mark_milestones(self):
        for milestone in CONFIG["milestones"]:
            path=ROOT/"summaries"/f"milestone-{milestone:04d}.json"
            if len(self.done)>=milestone and not path.exists():
                ids=sorted(self.done)
                save(path,dict(utc=utc(),milestone=milestone,completed=ids))
                self.event("MILESTONE",detail=str(milestone))
                self.summarize(milestone)

    def summarize(self,milestone):
        subprocess.run([sys.executable,str(DIR/"summarize.py"),"--milestone",str(milestone)],check=True)

    def queue(self,ids,workers):
        pending=[r for r in ids if r not in self.done and r not in self.terminal]
        while self.active or pending:
            if not self.stopping():
                if self.sample["disk_available"]<3*GIB:
                    self.event("RESOURCE_ERROR",detail="Less than 3 GiB free. Draining.")
                    self.graceful=True
                memory_limit=self.sample["memory_limit"]-CONFIG["system_reserve_gib"]*GIB
                available=memory_limit-self.sample["memory_used"]
                effective=max(0,min(workers,len(self.active)+int(available/max(1,self.peak_worker_estimate))))
                while pending and len(self.active)<effective and not self.stopping():
                    self.start(pending.pop(0))
                if pending and not self.active and effective==0 and not self.stopping():
                    self.event("RESOURCE_ERROR",detail="Insufficient memory for a new worker. Pausing.")
                    self.graceful=True
            retry=self.poll()
            pending.extend(retry)
            self.snapshot()
            if self.stopping() and not self.active:
                return
            if self.active or pending:
                time.sleep(5)

    def validate(self):
        self.phase="HISTORICAL LINUX VALIDATION"
        self.snapshot()
        log=BENCH/"linux-validation.log"
        with log.open("ab",buffering=0) as f:
            proc=subprocess.Popen(["flock",str(STAGING/"historical-validation.lock"),sys.executable,
                                   str(DIR/"worker.py"),"validate"],stdout=f,stderr=f)
        while proc.poll() is None:
            self.snapshot()
            time.sleep(5)
        if proc.returncode or not read(BENCH/"linux-validation/validation.json",{}).get("passed"):
            raise RuntimeError("Historical validation failed. See benchmark/linux-validation.log.")
        self.event("VALIDATION_PASS")

    def benchmark(self):
        chosen=read(BENCH/"selection.json")
        if chosen:
            self.peak_worker_estimate=chosen["observed_peak_worker_bytes"]
            return chosen["workers"]
        validation=read(BENCH/"linux-validation/COMPLETE.json",{})
        peak=max(int(1.85*GIB),validation.get("peak_rss",0))
        next_id=1
        table=[]
        for size in WORKER_PLAN["workers"]:
            first=WORKER_PLAN.get("resume_ids",{}).get(str(size),next_id)
            ids=list(range(first,first+size))
            next_id+=size
            self.phase=f"BENCHMARK {size} WORKERS"
            path=BENCH/f"workers-{size:02d}.json"
            info=read(path,{})
            safe=self.sample["memory_limit"]-CONFIG["system_reserve_gib"]*GIB
            if table:
                peak=max(row["max_worker_bytes"] for row in table)
            projected=max(size*peak, int(size*peak*1.12))
            if not info and (size>self.sample["affinity_vcpus"] or projected>safe):
                save(path,dict(workers=size,status="skipped_budget",projected_peak=projected,memory_budget=safe))
                continue
            if info.get("status")=="skipped_budget":
                continue
            if info.get("status")!="complete":
                start=info.get("started",time.time())
                self.peak_worker_estimate=peak
                save(path,dict(workers=size,status="running",started=start,ids=ids))
                self.queue(ids,size)
                if self.stopping():
                    return None
                cases=[self.done[r] for r in ids if r in self.done]
                elapsed=time.time()-start
                with (MON/"resource_usage.csv").open() as stream:
                    resource_rows=[r for r in csv.DictReader(stream)
                                   if r["phase"]==self.phase and float(r["epoch"])>=start]
                info=dict(workers=size,status="complete",started=start,ended=time.time(),ids=ids,
                          elapsed_seconds=elapsed,completed=len(cases),terminal=len(ids)-len(cases),
                          throughput=3600*len(cases)/elapsed,certified=sum(r["mle_certified"] for r in cases),
                          max_worker_bytes=max((r["peak_rss"] for r in cases),default=peak),
                          seconds=[r["fit_seconds"] for r in cases],
                          resource_sample_count=len(resource_rows))
                for key in ("memory_used","swap","instance_cpu_percent","host_cpu_steal_percent"):
                    values=[float(r[key]) for r in resource_rows if r[key]]
                    info[f"max_{key}"]=max(values) if values else None
                    info[f"mean_{key}"]=sum(values)/len(values) if values else None
                for key in ("throttled_ns","disk_read_bytes","disk_write_bytes"):
                    values=[int(r[key]) for r in resource_rows if r[key]]
                    info[f"delta_{key}"]=values[-1]-values[0] if values else None
                if cases:
                    info["mean_case_bytes"]=sum(f.stat().st_size for r in ids if r in self.done
                                                 for f in folder(r).rglob("*") if f.is_file())//len(cases)
                save(path,info)
            table.append(info)
            peak=max(peak,info["max_worker_bytes"])
        viable=[a for a in table if a["completed"] and a["terminal"]==0]
        if not viable:
            raise RuntimeError("No benchmark concurrency completed within the resource and reliability checks.")
        top=max(viable,key=lambda a:a["throughput"])
        self.peak_worker_estimate=peak
        save(BENCH/"selection.json",dict(workers=top["workers"],throughput=top["throughput"],
                                        selection="Maximum complete-replication throughput over safe measured waves",
                                        measured=table,est_total_hours=N/top["throughput"],
                                        observed_peak_worker_bytes=peak,
                                        estimated_total_storage_bytes=N*max(r.get("mean_case_bytes",0) for r in table)))
        self.event("BENCHMARK_COMPLETE",detail=f'workers={top["workers"]} throughput={top["throughput"]:.3f}/hour')
        return top["workers"]

    def main(self):
        self.validate()
        if self.stopping():
            return
        workers=self.benchmark()
        if workers is None:
            return
        self.phase="RUNNING"
        self.queue(range(1,CAP+1),workers)
        if CAP<N and not self.stopping() and len(self.done)+len(self.terminal)==CAP:
            self.summarize(CAP)
            save(ROOT/"summaries"/f"review-{CAP:04d}.json",
                 dict(utc=utc(),completed=sorted(self.done),terminal_errors=sorted(self.terminal),
                      certification_pass=sum(x["mle_certified"] for x in self.done.values()),dispatch_limit=CAP))
            self.phase=f"PAUSED AT {CAP}"
            self.event("REVIEW_PAUSE",detail=f"{len(self.done)} complete, {len(self.terminal)} terminal errors")
            self.snapshot()
        if not self.stopping() and len(self.done)+len(self.terminal)==N:
            self.phase="SUMMARIZING"
            self.snapshot()
            self.summarize(N)
            immutable=("config","environment","manifest","truth","benchmark","replications",
                       "checkpoints","summaries","figures","reports","code_snapshot")
            manifest=[]
            for name in immutable:
                for path in sorted((ROOT/name).rglob("*")):
                    if not path.is_file() or path.name=="final.sha256" or path.suffix in (".lock",".tmp"):
                        continue
                    with path.open("rb") as f:
                        checksum=hashlib.file_digest(f,"sha256").hexdigest()
                    manifest.append(f"{checksum}  {path.relative_to(ROOT)}")
            replace(ROOT/"manifest/final.sha256","\n".join(manifest)+"\n")
            self.phase="FINISHED ON SERVER"
            self.event("FINISHED",detail=f"{len(self.done)} complete, {len(self.terminal)} terminal errors")


def main():
    with (MON/"scheduler.lock").open("a") as lock:
        try:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            return
        scheduler=Scheduler()
        signal.signal(signal.SIGTERM,lambda *a:setattr(scheduler,"graceful",True))
        signal.signal(signal.SIGINT,lambda *a:setattr(scheduler,"graceful",True))
        try:
            scheduler.main()
            if scheduler.stopping():
                scheduler.phase="PAUSED"
            scheduler.snapshot()
        except BaseException as exc:
            scheduler.phase="BLOCKED"
            scheduler.event("SCHEDULER_ERROR",detail=str(exc))
            scheduler.snapshot()
            raise


if __name__=="__main__":
    main()
