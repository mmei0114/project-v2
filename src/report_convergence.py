"""Aggregate the frozen convergence study without altering historical results."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from study import atomic_json

ROOT = Path("results/convergence")
METHODS = {"mcem":"Adaptive MCEM","pxmcem":"PX-MCEM","pxsquare":"PX + SQUAREM",
           "pxecme":"PX + loading ECME"}


def load(path):
    return json.loads(Path(path).read_text())


def report(cfg,partial):
    reference = {}
    frozen = {}
    det = {}
    runs = []
    running = []
    deferred = []
    missing = []
    lim = cfg["thresholds"]
    warmer = {}
    for file in ROOT.glob("warm-ghref-*.json"):
        w = load(file)
        high = w["gh"]
        audit = w.get("higher_order_audit",w["audit"])
        credible = (high["invariant"]<lim["legacy_score"] and high["min_pi"]>.002 and
                     high["min_loading_sv"]>1e-6 and w["trace"][-1]["chart_score"]<=.002 and
                     max(abs(a["ll"]-high["ll"]) for a in audit)<=.75)
        warmer[w["rep"]] = dict(start=w["start"],ll=high["ll"],score=high["invariant"],
                                 input_ll=w["input"]["ll"],credible=bool(credible),
                                 chart_score=w["trace"][-1]["chart_score"],time=w["time"],
                                 checking_orders=[a["power"] for a in audit])
    for r in cfg["replicates"]:
        reference[r] = {}
        frozen[r] = {}
        for s in cfg["starts"]:
            for prefix,store in (("ref",frozen),("ghref",reference)):
                file = ROOT/f"{prefix}-{r}-{s}.json"
                if not file.exists():
                    missing.append(file.name)
                    continue
                item = load(file)
                vals = [x["ll"] for x in item["audit"]]
                l = dict(ll_audits=vals,qmc_range=max(vals)-min(vals),runtime=item["time"])
                if prefix=="ref":
                    l.update(frozen_ll=item["trace"][-1]["frozen_ll"],
                             audit_score=item["audit"][-1]["invariant"])
                else:
                    hi = item["gh"]
                    l.update(gh9_ll=hi["ll"],gh9_score=hi["invariant"],
                             chart_score_per_subject=item["trace"][-1]["chart_score"],
                             credible=bool(hi["invariant"]<lim["legacy_score"] and
                                 hi["min_pi"]>.002 and hi["min_loading_sv"]>1e-6 and
                                 item["trace"][-1]["chart_score"]<=.002 and
                                 max(abs(x-hi["ll"]) for x in vals)<=.75))
                store[r][s] = l

        det[r] = {}
        s = cfg["detailed_start"]
        for method in ("em4","em","pxem"):
            name = ROOT/f"{method}-{r}-{s}.json"
            if name.exists():
                item = load(name)
                t = item["trace"]
                det[r][method] = dict(n=len(t),ll=item["audit"][-1]["ll"],
                                      score=item["audit"][-1]["invariant"],
                                      residual=t[-1]["residual"],change_D=t[-1]["cov_change"],
                                      elapsed=item["time"],first_ll=t[0]["old_ll"])
            else:
                missing.append(name.name)

        for s in cfg["starts"]:
            for method in METHODS:
                if method in ("pxsquare","pxecme") and s!=cfg["detailed_start"]:
                    continue
                name = ROOT/f"{method}-{r}-{s}.json"
                if not name.exists():
                    missing.append(name.name)
                    log = name.with_suffix(".jsonl")
                    if log.exists():
                        contents = log.read_text()
                        lines = contents.splitlines()
                        # A process may be in the middle of writing the final line.
                        if lines and not contents.endswith("\n"):
                            lines = lines[:-1]
                        trace = [v for line in lines if (v:=json.loads(line)).get("kind")=="accepted"]
                        running.append(dict(rep=r,start=s,method=method,trajectory=trace,
                                            pending=True))
                    continue
                run = load(name)
                if run.get("deferred"):
                    deferred.append(run)
                    continue
                t = run["trajectory"]
                attempts = [a for a in run["attempts"] if a["route"]]
                v = run["terminal"]
                endpoint_file = name.with_name("endpoint-"+name.name)
                endpoint = load(endpoint_file) if endpoint_file.exists() else None
                gh = endpoint.get("order9",endpoint) if endpoint else None
                ll = gh["ll"] if gh else v[-1]["ll"]
                matched = reference[r].get(s)
                gap = matched["gh9_ll"]-ll if matched else None
                credible = matched is not None and matched["credible"]
                gap_all = max((x["gh9_ll"] for x in reference[r].values()),default=None)
                recent = attempts[-1] if attempts else None
                qs = recent["diagnostics"]["q_gain"] if recent else {}
                pd = run["diag"][-1]["rows"].values()
                gh_tol = lim["reference_gap_per_subject"]*400
                q_chain_ok = bool(qs.get("rhat") is not None and qs.get("ess") is not None and
                                  qs["rhat"]<=lim["rhat"] and qs["ess"]>=lim["bulk_ess"])
                passed = bool(run["locally_certified"] and q_chain_ok and credible and
                              gh and gh["invariant"]<lim["legacy_score"] and
                              max(abs(matched["gh9_ll"]-x["ll"]) for x in v+[gh])<=gh_tol)
                warm = warmer.get(r)
                warm_gap = warm["ll"]-ll if warm else None
                warm_pass = bool(run["locally_certified"] and q_chain_ok and warm and
                                 warm["credible"] and gh and gh["invariant"]<lim["legacy_score"] and
                                 max(abs(warm["ll"]-x["ll"]) for x in v+[gh])<=gh_tol)
                if warm and warm["credible"]:
                    gap_all = max(gap_all if gap_all is not None else -np.inf,warm["ll"])
                global_near = bool((passed or warm_pass) and gap_all-ll<=gh_tol)
                near_time = next((p["elapsed"] for p in t
                    if p["ll"]>=run["archived_ll"]+5 and p["score"]["invariant"]<lim["legacy_score"]),None)
                runs.append(dict(rep=r,start=s,method=method,status=run["status"],
                                 origin="archived checkpoint" if method=="pxecme" else "data-driven",
                                 iterations=len(t),attempts=len(run["attempts"]),sweeps=run["sample_count"],
                                 ll=ll,endpoint_gh=endpoint,
                                 ll_audit_range=max(x["ll"] for x in v)-min(x["ll"] for x in v),
                                 own_reference_gap=gap,best_reference_gap=gap_all-ll if gap_all else None,
                                 warm_reference_gap=warm_gap,certified_warm=warm_pass,
                                 ref_within_tolerance=bool(credible and
                                      max(abs(matched["gh9_ll"]-x["ll"]) for x in v)<=gh_tol),
                                 arch_gain=ll-run["archived_ll"],locally_certified=run["locally_certified"],
                                 certified_matched=passed,certified_best=global_near,
                                 score=(gh if gh else v[-1])["invariant"],rotation=v[-1]["rotation"],
                                 recent_D=[p["cov_change"] for p in t[-3:]],
                                 terminal_rhat=max((x["rhat"] for x in pd if x["rhat"] is not None),default=None),
                                 terminal_ess=min((x["ess"] for x in pd if x["ess"] is not None),default=None),
                                 m_score=recent["residual"] if recent else None,
                                 target_rhat=qs.get("rhat"),target_ess=qs.get("ess"),
                                 q_mcse=recent["mcse"] if recent else None,
                                 guard_routes=sum(p["route"]=="observed guard" for p in attempts),
                                 extrapolations=sum(any(x["guards"][-1]["accepted"] for x in v["sq"])
                                                     for v in t),
                                 ecme_blocks=sum(bool(x.get("ecme",{}) and x["ecme"]["accepted"]) for x in t),
                                 time=run["total_time"],trace_time=run["time"],
                                 screen_time_archived_plus_5=near_time,
                                 trajectory=t))
    if not partial and missing:
        raise SystemExit("Pending recorded experiments: "+", ".join(missing))

    rows = {}
    for r in cfg["replicates"]:
        filename = ROOT/f"checkpoint-{r}.json"
        if filename.exists():
            rows[r] = load(filename)
    supplement = {}
    for name in ("validation","missing-information","burn-and-chain-precision","noise-floor"):
        p = ROOT/f"{name}.json"
        if p.exists():
            supplement[name] = load(p)
    replay = {}
    for path in sorted(ROOT.glob("replay-*.json")):
        row = load(path)
        replay[path.stem] = {k:v for k,v in row.items() if k!="p"}
    out = dict(pending=missing,checkpoint=rows,deterministic=det,frozen=frozen,reference=reference,
               warm_reference=warmer,
               supp=supplement,replay=replay,runs=runs,running=running,deferred=deferred)
    atomic_json(ROOT/"summary.json",out)
    draw(cfg,runs+running,reference)
    witness = next((r for r in runs if r["rep"]==1 and r["start"]==0 and
                    r["method"]=="pxsquare" and r["certified_matched"]),None)
    if witness:
        quantities = {"CnvEndLL":f'{witness["ll"]:.2f}',
                      "CnvGap":f'{witness["own_reference_gap"]:.2f}',
                      "CnvResidual":f'{witness["score"]:.6f}'}
        warm_witness = next((r for r in runs if r["rep"]==0 and r["start"]==0 and
                             r["method"]=="pxsquare" and r["certified_warm"]),None)
        if warm_witness:
            quantities["CnvWarm"] = f'{warmer[0]["ll"]:.2f}'
            quantities["CnvWarmGap"] = f'{warm_witness["warm_reference_gap"]:.2f}'
        gen = Path("slides/generated/convergence_followup.tex")
        gen.write_text("\n".join("\\newcommand{\\%s}{%s}" % (key,val)
                                 for key,val in quantities.items())+"\n")
    print(f"{len(runs)} completed adaptive fits, {len(deferred)} intentionally deferred, "
          f"and {len(missing)} pending run records.")
    for r in runs:
        g = r["own_reference_gap"]
        print(r["rep"],r["start"],r["method"],r["status"],
              "gap",round(g,3) if g is not None else None,
              "stationarity",round(r["score"],5),
              "certified",r["certified_matched"],"post hoc warm",r["certified_warm"])


def draw(cfg,runs,reference):
    fig,axes = plt.subplots(2,2,figsize=(10,6.2),layout="constrained")
    colors = {"mcem":"#007E80","pxmcem":"#AA6329","pxsquare":"#355878"}
    for j,r in enumerate(cfg["replicates"]):
        for run in runs:
            if run["rep"]!=r or run["start"]!=cfg["detailed_start"] or run["method"]=="pxecme":
                continue
            t = run["trajectory"]
            a = [v["elapsed"]/60 for v in t]
            label = METHODS[run["method"]]
            if run.get("pending"):
                label += " (in progress)"
            color = colors[run["method"]]
            axes[0,j].plot(a,[v["ll"] for v in t],color=color,label=label)
            axes[1,j].semilogy(a,[v["cov_change"] for v in t],color=color)
        ref = reference[r].get(cfg["detailed_start"])
        if ref is not None:
            axes[0,j].axhline(ref["gh9_ll"],color="#444444",ls="--",label="GH9 reference")
        axes[0,j].set(title=f"Primary dataset {r+1}, start 1",ylabel="RQMC log likelihood (nats)")
        axes[1,j].axhline(cfg["thresholds"]["recent_covariance_change"],color="#444444",ls="--")
        axes[1,j].set(xlabel="Wall time (minutes)",ylabel="Maximum relative change in D")
        if axes[0,j].get_legend_handles_labels()[0]:
            axes[0,j].legend(frameon=False)
    fig.savefig("figures/mcem-convergence.png",dpi=170)


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--partial",action="store_true")
    opts = cli.parse_args()
    report(load("configs/convergence.json"),opts.partial)
