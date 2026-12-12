"""Verify independent local usability and publish a 100-case review inventory."""
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np

from sync import ROOT, hashfile, verify
from summarize import aggregate, gather, write


def main():
    remote=ROOT/"summaries/review-0100.json"
    state=json.loads(remote.read_text())
    completed=set(state["completed"])
    terminal=set(state["terminal_errors"])
    expected=set(range(1,101))
    if completed & terminal or completed|terminal!=expected:
        raise ValueError("Review IDs do not exactly partition 0001–0100.")
    manifest=json.loads((ROOT/"manifest/seeds.json").read_text())
    verification=json.loads((ROOT/"monitor/local-verified.json").read_text())
    active_roles=("data_seed","test_seed","init_seed","fit_seed","train_integration_seed","test_integration_seed")
    if len(manifest)!=1000 or len({case[k] for case in manifest for k in active_roles})!=6000:
        raise ValueError("Formal seed roles are not unique.")
    terminal_issues=[]
    lines=[]
    for i in sorted(expected):
        rel=f"replications/replication_{i:04d}"
        folder=ROOT/rel
        name="COMPLETE.json" if i in completed else "TERMINAL_ERROR.json"
        marker=folder/name
        current=json.loads(marker.read_text())
        if hashfile(marker)!=verification[rel]:
            raise ValueError(f"Remote-to-local marker mismatch in {rel}")
        verify(folder,current)
        if i in completed:
            if current["meta"]!=manifest[i-1]:
                raise ValueError(f"Frozen seed metadata differ in {rel}")
            with np.load(folder/"predictions.npz",allow_pickle=False) as d:
                for phase,n in (("train",400),("test",120)):
                    if d[f"{phase}_response"].shape!=(n,50) or d[f"{phase}_b"].shape!=(n,10):
                        raise ValueError(f"Data dimensions differ in {rel}")
                    for method in ("mle","full","pca","marginal","latent"):
                        tau=d[f"{phase}_{method}"]
                        if not np.isfinite(tau).all() or np.max(abs(tau.sum(1)-1))>1e-9:
                            raise ValueError(f"Invalid posterior in {rel}: {phase} {method}")
                        np.testing.assert_array_equal(tau.argmax(1),d[f"{phase}_{method}_map"])
            for path in sorted(folder.rglob("*")):
                if path.is_file():
                    lines.append(f"{hashfile(path)}  {path.relative_to(ROOT)}")
        else:
            terminal_issues.append(current)
            lines.append(f"{hashfile(marker)}  {marker.relative_to(ROOT)}")
    rows, recorded_errors=gather(expected)
    if len(rows)!=len(completed) or len(recorded_errors)!=len(terminal):
        raise ValueError("Error rebuilding the review record.")
    estimates=aggregate(rows,100)
    saved=json.loads((ROOT/"summaries/estimates-0100.json").read_text())["all"]
    from sync import equivalent
    if not equivalent(estimates,saved):
        raise ValueError("Independent local reconstruction differs from server estimates.")
    for prefix in ("config","environment","manifest","truth","benchmark","summaries","reports","code_snapshot"):
        for path in sorted((ROOT/prefix).rglob("*")):
            if path.is_file() and path.name not in ("review-0100.sha256","local-review-0100.json"):
                lines.append(f"{hashfile(path)}  {path.relative_to(ROOT)}")
    checks=ROOT/"manifest/review-0100.sha256"
    tmp=checks.with_suffix(".tmp")
    tmp.write_text("\n".join(lines)+"\n")
    tmp.replace(checks)
    counters=Counter(k for x in rows for k,v in x["fit"]["certificate"]["criteria"].items() if not v)
    result=dict(verified_at_utc=datetime.now(timezone.utc).isoformat(),completed=len(completed),
                terminal_errors=terminal_issues,latest_allowed_replication=100,certificate_failures=dict(counters),
                certified=sum(x["status"]["mle_certified"] for x in rows),
                oracle_precision_issues=sum(x["status"]["oracle_issue"] is not None for x in rows),
                full_scope="review 1–100",checked_file_count=len(lines),
                final_statistics_match=True)
    write(ROOT/"summaries/local-review-0100.json",result)
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    main()
