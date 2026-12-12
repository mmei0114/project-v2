"""Verify every downloaded task's recorded digests before marking it local."""
from datetime import datetime,timezone
from common import ROOT, digest, read, write


def main():
    manifest=read(ROOT/"manifest/tasks.json")
    if not manifest:
        return
    jobs={r["id"]:r for r in manifest["jobs"]}
    local=ROOT/"monitor/local-verified.txt"
    names=[]
    for p in (ROOT/"tasks").glob("*/status.json"):
        row=read(p)
        if row["job"]!=jobs[p.parent.name]:
            raise ValueError(f"Task ID or seed metadata changed: {p}")
        for filename,expected in row.get("sha256",{}).items():
            if digest(p.parent/filename)!=expected:
                raise ValueError(f"Task checksum differs: {p.parent/filename}")
        names.append(str(p.relative_to(ROOT)))
    temp=local.with_suffix(".tmp")
    temp.write_text("".join(p+"\n" for p in sorted(names)))
    temp.replace(local)
    final=ROOT/"manifest/final.sha256"
    if final.is_file():
        for line in final.read_text().splitlines():
            expected,path=line.split("  ",1)
            if digest(ROOT/path)!=expected:
                raise ValueError(f"Server final checksum differs: {path}")
        if len(names)!=len(jobs):
            raise ValueError("Final inventory does not cover every planned task.")
        import report
        reference=read(ROOT/"summaries/extension-analysis.json")
        rebuilt=report.data()
        def equivalent(x,y):
            if isinstance(x,dict) and isinstance(y,dict):
                return x.keys()==y.keys() and all(equivalent(x[k],y[k]) for k in x)
            if isinstance(x,list) and isinstance(y,list):
                return len(x)==len(y) and all(equivalent(a,b) for a,b in zip(x,y))
            if isinstance(x,float) and isinstance(y,float):
                from math import isclose
                return isclose(x,y,rel_tol=1e-11,abs_tol=1e-12)
            return x==y
        if not equivalent(reference,rebuilt):
            raise ValueError("Rebuilt local statistics differ from the final server report.")
        write(ROOT/"summaries/local-rebuild.json",rebuilt)
        write(ROOT/"summaries/local-final-validation.json",dict(verified_tasks=len(names),
              checksum=digest(final),verified_at=datetime.now(timezone.utc).isoformat()))


if __name__=="__main__":
    main()
