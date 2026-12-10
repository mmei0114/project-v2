"""Pair the archived and frozen hybrid estimates at the same evaluation precision."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from math import sqrt
from pathlib import Path

import numpy as np
from scipy.stats import norm, t

from adaptive_mcem import fitted
from guarded_validation import Precision
from joint_validation import high_values, matched_ok
from model import simulate
from study import atomic_json, learned_metrics
from validate_fixed_endpoint import BASE_CONFIG, CONFIG, ROOT, STUDY, digest, history, protocol, read


METRICS = {
    "rel_D": ("Full-truth relative covariance error", -1),
    "target_dist": ("PCA-target covariance error", -1),
    "beta_rmse": ("Fixed-effect RMSE", -1),
    "ari": ("ARI", 1),
    "accuracy": ("Four-class accuracy", 1),
    "fixed": ("Fixed-effect grouping accuracy", 1),
    "covariance": ("Covariance grouping accuracy", 1),
    "brier": ("Brier score", -1),
    "test.ari": ("Held-out ARI", 1),
    "test.accuracy": ("Held-out four-class accuracy", 1),
    "test.fixed": ("Held-out fixed-effect grouping", 1),
    "test.covariance": ("Held-out covariance grouping", 1),
    "test.brier": ("Held-out Brier score", -1),
    "test_logscore": ("Held-out log score per subject", 1),
    "train_ll": ("Training log likelihood, nats", 1),
}


def metric(row, dotted):
    for k in dotted.split("."):
        row = row.get(k) if isinstance(row, dict) else None
    return row


def interval(values):
    n = len(values)
    mean = float(np.mean(values))
    half = float(t.ppf(.975,n-1)*np.std(values,ddof=1)/sqrt(n)) if n>1 else None
    return [mean-half,mean+half] if half is not None else None


def paired(rows):
    result = {}
    for key,(label,direction) in METRICS.items():
        old, new = [], []
        for r in rows:
            if "old" not in r:
                continue
            a,b = metric(r["old"],key),metric(r["new"],key)
            if a is not None and b is not None:
                old.append(a)
                new.append(b)
        if old:
            diff = np.asarray(new)-np.asarray(old)
            wins = direction*diff
            result[key] = dict(label=label,n=len(old),old=float(np.mean(old)),new=float(np.mean(new)),
                               difference=float(diff.mean()),ci95=interval(diff),
                               improved=int((wins>1e-12).sum()),worsened=int((wins< -1e-12).sum()))
    return result


def summary_seconds(values):
    if not values:
        return None
    x = np.asarray(values)
    return dict(n=len(x),minimum=float(x.min()),median=float(np.median(x)),
                p90=float(np.quantile(x,.90)),maximum=float(x.max()))


def wilson(k,n):
    if not n:
        return None
    p = k/n
    z = norm.ppf(.975)
    t_ = z*z/n
    center = (p+t_/2)/(1+t_)
    half = z*sqrt(p*(1-p)/n+t_/(4*n))/(1+t_)
    return [max(0.,center-half),min(1.,center+half)]


def score_pair(root,rep,scenario,initialization):
    new_path = root/f"hybrid-{rep:02d}.json"
    new = read(new_path)
    archive = history(rep,scenario)
    signature = digest(CONFIG)
    assert new["protocol_sha256"]==signature
    path = root/f"paired-assessment-{rep:02d}.json"
    archive_path = f"results/runs/{scenario}-{rep:02d}-mcem.json"
    inputs = dict(result=digest(new_path),archive=digest(Path(archive_path)))
    if path.exists():
        saved = read(path)
        if saved["inputs"]==inputs:
            needs_phase_times = "error" not in new and "px_seconds" not in saved
            if "hybrid_start" not in saved or needs_phase_times:
                saved["hybrid_start"] = initialization
                if needs_phase_times:
                    saved["px_seconds"] = new["run"]["starting"]["time"]
                    saved["newton_seconds"] = new["run"]["joint"]["time"]
                atomic_json(path,saved)
            return saved
    historical = archive["starts"][archive["selected"]]
    row = dict(rep=rep,scenario=scenario,inputs=inputs,old_selected=archive["selected"],
               hybrid_start=initialization,
               old_certified=historical["converged"],old_status=historical["status"],
               old_selected_seconds=historical["runtime"],old_search_seconds=archive["fit_runtime"])
    if "error" in new:
        row.update(error=new["error"],certified=False,criteria={},new_total_seconds=new["seconds"])
        atomic_json(path,row)
        return row
    assert archive["seeds"]["data"]==new["data_seed"]
    assert archive["seeds"]["test"]==new["test_seed"]
    cfg = read(BASE_CONFIG)
    opts = archive["settings"].copy()
    del opts["r"],opts["K"]
    d,y,truth = simulate(new["data_seed"],**opts)
    dt,yt,_ = simulate(new["test_seed"],**dict(opts,n=read(STUDY)["test_n"]))
    policy = Precision(d,cfg)
    order = new["likelihood"]["hermite"][-1]["order"]
    def evaluator(dd,pa,seed):
        return policy.hermite(pa,order,d=dd)
    oldp = fitted(archive["metrics"])
    previous = learned_metrics(d,y,truth,dt,yt,oldp,archive["seeds"]["evaluate"],evaluate=evaluator)
    ref = new["reference"]
    cutoff = max(x["ll"] for x in high_values(ref))-d.n*cfg["thresholds"]["reference_gap_per_subject"]
    # A low archive likelihood resolves many comparisons. Only label close cases from
    # an independent endpoint audit. All values and the screening gap are retained.
    oldv = policy.hermite(oldp,order)
    screening_buffer = 2*cfg["audit"]["rqmc_agreement"]
    if oldv["ll"]<cutoff-screening_buffer:
        old_numeric = dict(result="below common target at Hermite screen",
                           likelihood=oldv["ll"],margin=cutoff-oldv["ll"])
    else:
        a = policy.endpoint(oldp,new["seed"]+172907)
        result = ("meets common numerical target" if matched_ok(a,cutoff,cfg["thresholds"])
                  else "does not meet common target after independent audit" if a["trusted"]
                  else "old endpoint integration unresolved")
        old_numeric = dict(result=result,likelihood=oldv["ll"],audit=a)
    row.update(old=previous,new=new["recovery"],order=order,certified=new["certificate"]["certified"],
               criteria=new["certificate"]["criteria"],reference_gap=new["certificate"]["conservative_gap"],
               fit_status=new["run"]["joint"]["status"],px_status=new["run"]["starting"]["status"],
               new_fit_seconds=new["run"]["optimization_seconds"],new_total_seconds=new["seconds"],
               px_seconds=new["run"]["starting"]["time"],newton_seconds=new["run"]["joint"]["time"],
               new_audit_seconds=new["seconds"]-new["run"]["optimization_seconds"],
               common_ll_target=cutoff,old_numeric=old_numeric,
               new_numeric=matched_ok(new["likelihood"],cutoff,cfg["thresholds"]))
    atomic_json(path,row)
    return row


def cohorts(rows,preregistered_frozen,dataset_count,tuning_reps):
    untuned = sorted(set(range(dataset_count))-set(tuning_reps))
    formal_holdout = sorted(set(untuned)-set(preregistered_frozen))
    specifications = [
        ("all", "All main datasets", range(dataset_count)),
        ("tuning", "Used for algorithm development", tuning_reps),
        ("untuned", "Never used for algorithm tuning", untuned),
        ("frozen_validation", "External frozen validation", preregistered_frozen),
        ("formal_holdout", "Additional formal datasets", formal_holdout),
    ]
    out = {}
    for key,title,ids in specifications:
        tracked = [r for r in rows if r["rep"] in ids]
        k = sum(r["certified"] for r in tracked)
        n = len(tracked)
        out[key] = dict(title=title,expected=len(ids),finished=n,pass_count=k,
                        fitted=sum("new" in r for r in tracked),ci95=wilson(k,n),
                        old_cert=sum(r["old_certified"] for r in tracked),
                        starts_matched=sum(r["old_selected"]==r["hybrid_start"] for r in tracked
                                           if "hybrid_start" in r),
                        fit_stops=dict(Counter(r["fit_status"] for r in tracked if "fit_status" in r)),
                        failed_checks=dict(Counter(k for r in tracked for k,v in r["criteria"].items() if not v)),
                        assessment=paired(tracked),
                        costs={k:summary_seconds([r[k] for r in tracked if r.get(k) is not None and
                                                  (not k.startswith("new_") or r["certified"])])
                               for k in ("old_selected_seconds","old_search_seconds","new_fit_seconds",
                                         "new_audit_seconds","new_total_seconds","px_seconds","newton_seconds")},
                        all_fit_budget=summary_seconds([r["new_fit_seconds"] for r in tracked
                                                       if "new_fit_seconds" in r]),
                        all_end_to_end=summary_seconds([r["new_total_seconds"] for r in tracked
                                                      if "new_total_seconds" in r]),
                        old_numerical=dict(Counter(r["old_numeric"]["result"] for r in tracked if "old_numeric" in r)),
                        new_numerical=sum(r.get("new_numeric",False) for r in tracked))
    return out


def number(x, digits=4):
    return "—" if x is None else f"{x:.{digits}f}"


def render(out):
    groups = out["cohorts"]
    main = groups["all"]
    lines = ["# Frozen hybrid rollout", "",
             "Main results are final only when all fifty records are present. Comparisons include every pair with estimates, irrespective of certification.",
             "", "## Convergence across datasets", "",
             "| Cohort | Finished / planned | Certified | 95% Wilson interval among finished | Archived certificates |",
             "|---|---:|---:|---:|---:|"]
    for x in groups.values():
        ci = "—" if x["ci95"] is None else "–".join(f"{v:.1%}" for v in x["ci95"])
        lines.append(f'| {x["title"]} | {x["finished"]}/{x["expected"]} | '
                     f'{x["pass_count"]}/{x["finished"]} | {ci} | {x["old_cert"]} |')
    if main["failed_checks"]:
        lines += ["", "Failed endpoint checks among finished runs"]
        lines += [f"- {k} · {v}" for k,v in main["failed_checks"].items()]
    lines += ["", "The archived counts use the original method’s rule. The new certificate requires fixed-point, curvature, likelihood and independent chain evidence. "
             "Datasets 1–10 were used during development. Datasets 11–20 contributed to the frozen rollout decision. Datasets 21–50 did neither.",
             "", "## Paired recovery and prediction", "",
             "| Outcome | Pairs | Old | Hybrid | Hybrid minus old | 95% paired interval | Improved / worsened |",
             "|---|---:|---:|---:|---:|---|---:|"]
    for x in main["assessment"].values():
        ci = "—" if x["ci95"] is None else ", ".join(number(v) for v in x["ci95"])
        lines.append(f'| {x["label"]} | {x["n"]} | {number(x["old"])} | {number(x["new"])} | '
                     f'{number(x["difference"])} | {ci} | {x["improved"]}/{x["worsened"]} |')
    lines += ["","Old and new parameters use the same evaluation rule, data and held-out subjects on each replicate. "
             "Labels are aligned on training subjects and then fixed for the corresponding held-out assessment. "
             "Training log likelihood uses total nats. Held-out log score uses nats per subject. "
             "The paired intervals describe between-dataset variation and intervals are unadjusted for simultaneous comparisons. "
             f'The archived selected start matches the hybrid start on {main["starts_matched"]}/{main["finished"]} recorded pairs.',
             "", "### Differences outside the tuning group", "",
             "| Outcome | Pairs | Hybrid minus old | 95% paired interval |",
             "|---|---:|---:|---|"]
    for x in groups["untuned"]["assessment"].values():
        ci = "—" if x["ci95"] is None else ", ".join(number(v) for v in x["ci95"])
        lines.append(f'| {x["label"]} | {x["n"]} | {number(x["difference"])} | {ci} |')
    lines += [
             "", "## Cost of reaching independently supported accuracy", "",
             "| Clock | Number | Min s | Median s | 90th percentile s | Max s |",
             "|---|---:|---:|---:|---:|---:|"]
    labels = dict(old_selected_seconds="Original selected fit",old_search_seconds="Original two-start search",
                  px_seconds="Adaptive PX phase",newton_seconds="Joint Newton phase",
                  new_fit_seconds="Hybrid fit, certified endpoints",new_audit_seconds="Fixed-endpoint audit",
                  new_total_seconds="Hybrid fit plus audit, certified endpoints")
    for k in ("old_selected_seconds","old_search_seconds","px_seconds","newton_seconds",
              "new_fit_seconds","new_audit_seconds","new_total_seconds"):
        v = main["costs"][k]
        if v:
            lines.append(f'| {labels[k]} | {v["n"]} | {number(v["minimum"],1)} | {number(v["median"],1)} | '
                         f'{number(v["p90"],1)} | {number(v["maximum"],1)} |')
    for label,k in (("Hybrid fit, all estimated endpoints","all_fit_budget"),
                    ("Hybrid fit plus audit, all finished endpoints","all_end_to_end")):
        v = main[k]
        if v:
            lines.append(f'| {label} | {v["n"]} | {number(v["minimum"],1)} | {number(v["median"],1)} | '
                         f'{number(v["p90"],1)} | {number(v["maximum"],1)} |')
    lines += ["","The hybrid run uses a soft optimization clock cap. Endpoint timing includes fixed-map checks, local numerical polishing and chain diagnostics. "
             "Wall-clock times depend on worker contention. Archived timings were collected in the original study.",
             "", f'{main["new_numerical"]} finished hybrid endpoints passed the common likelihood and observed-score target. '
             "The threshold for that comparison is the local reference’s conservative upper estimate minus the original gap allowance.",
             "", "Archived endpoint accuracy screening"]
    lines += [f"- {k} · {v}" for k,v in main["old_numerical"].items()]
    lines += ["","A clearly sub-target archived likelihood does not provide a time to the common accuracy target. "
             "Closest archived estimates receive the same independent endpoint precision checks. Archived run times describe their actual endpoints. "
             "The six-case matched continuation supplies local equal-accuracy times below. Its start is a previous fitted checkpoint.",
             "", "| Dataset | Adaptive PX-MCEM (s) | Guarded PX + SQUAREM (s) | Joint Newton refinement (s) |",
             "|---:|---:|---:|---:|"]
    for r in out["continuation_timing"]:
        durations = [number(r["time"].get(k),1) for k in ("pxmcem","pxsquare","joint")]
        lines.append(f'| {r["rep"]+1} | '+" | ".join(durations)+" |")
    lines += ["","Missing times correspond to no independently verified crossing within the original continuation budget. "
             "These times exclude retrospective confirmation of the first adequate iterate.",
             "", "## Sensitivity inventory", "",
             "| Scenario | Finished / planned | Certified | Relative covariance error difference | Held-out log score difference |",
             "|---|---:|---:|---:|---:|"]
    for s,x in out["sensitivity"].items():
        a = x["assessment"]
        lines.append(f'| {s} | {x["finished"]}/{x["expected"]} | {x["certified"]} | '
                     f'{number((a.get("rel_D") or {}).get("difference"))} | '
                     f'{number((a.get("test_logscore") or {}).get("difference"))} |')
    (ROOT/"formal-report.md").write_text("\n".join(lines)+"\n")


def continuation_cost():
    from joint_validation import ROOT as JOINT_ROOT
    match = read(JOINT_ROOT/"summary.json")["comparisons"]
    times = {}
    for r in match:
        entry = times.setdefault(r["rep"],{})
        entry[r["method"]] = (r["first"] or {}).get("seconds")
    return [dict(rep=k,time=v) for k,v in sorted(times.items())]


def plot_paired(out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    groups = out["cohorts"]
    table = groups["all"]["assessment"]
    keys = ("rel_D","ari","fixed","covariance","brier","test.ari","test.brier","test_logscore")
    if not all(k in table and table[k]["ci95"] for k in keys):
        return
    titles = ("Covariance error","ARI","Fixed-effect groups","Covariance groups",
              "Brier score","Held-out ARI","Held-out Brier","Held-out log score")
    fig,axes = plt.subplots(2,4,figsize=(10.7,4.1),layout="constrained")
    teal,slate,gray = "#007e80","#486273","#7e868c"
    for ax,k,title in zip(axes.flat,keys,titles):
        ax.axvline(0,color=gray,linewidth=.8,linestyle="--")
        ax.set_title(title,fontsize=10)
        mult = 100 if k in ("fixed","covariance") else 1
        for y,cohort,color in ((1,"all",teal),(0,"untuned",slate)):
            r = groups[cohort]["assessment"].get(k)
            if r and r["ci95"]:
                center = r["difference"]
                lo,hi = r["ci95"]
                ax.errorbar(center*mult,y,xerr=[[mult*(center-lo)],[mult*(hi-center)]],
                            fmt="o",color=color,capsize=3,markersize=4,linewidth=1.35)
        ax.set_ylim(-.7,1.7)
        ax.set_yticks([])
        ax.spines[["left","right","top"]].set_visible(False)
        ax.tick_params(axis="x",labelsize=8)
        unit = "percentage points" if mult==100 else "nats per subject" if k=="test_logscore" else ""
        ax.set_xlabel(unit,fontsize=8)
    from matplotlib.lines import Line2D
    marks = [
        Line2D([0],[0],marker="o",color=teal,label=f'All pairs ({groups["all"]["fitted"]})'),
        Line2D([0],[0],marker="o",color=slate,label=f'Unused for tuning ({groups["untuned"]["fitted"]})'),
    ]
    fig.legend(handles=marks,loc="outside lower center",ncols=2,frameon=False,fontsize=9)
    fig.suptitle("Hybrid minus archived estimates with 95% paired intervals",
                 fontsize=13,color="#112f40")
    fig.savefig(ROOT/"paired-recovery.pdf")
    fig.savefig(ROOT/"paired-recovery.png",dpi=180)
    plt.close(fig)


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--jobs",type=int,default=2)
    cli.add_argument("--figure",action="store_true")
    args = cli.parse_args()
    cfg,study = protocol(),read(STUDY)
    dataset_count = study["primary_reps"]
    cases = {}
    for scenario in ["main",*cfg["sensitivity_scenarios"]]:
        root = ROOT if scenario=="main" else ROOT/scenario
        n = dataset_count if scenario=="main" else study["sensitivity_reps"]
        cases[scenario] = [(root,i,scenario,cfg["initialization"]) for i in range(n)
                           if (root/f"hybrid-{i:02d}.json").is_file()]
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        done = {s:[pool.submit(score_pair,*args) for args in inputs] for s,inputs in cases.items()}
        rows = {s:[f.result() for f in fs] for s,fs in done.items()}
    tuning = read(BASE_CONFIG)["primary_replicates"]
    group = cohorts(rows["main"],cfg["validation_replicates"],dataset_count,tuning)
    sensitivity = {s:dict(expected=study["sensitivity_reps"],finished=len(v),
                          certified=sum(x["certified"] for x in v),assessment=paired(v))
                   for s,v in rows.items() if s!="main"}
    expected = {"main":dataset_count,**dict.fromkeys(cfg["sensitivity_scenarios"],study["sensitivity_reps"])}
    out = dict(protocol_sha256=digest(CONFIG),cohorts=group,sensitivity=sensitivity,
               continuation_timing=continuation_cost(),
               main_rows=rows["main"],complete=all(len(cases[k])==n for k,n in expected.items()))
    atomic_json(ROOT/"formal-summary.json",out)
    render(out)
    if args.figure or out["complete"]:
        plot_paired(out)
    print(f'{group["all"]["finished"]}/{dataset_count} main and '
          f'{sum(x["finished"] for x in sensitivity.values())} sensitivity assessments collected.')


if __name__=="__main__":
    main()
