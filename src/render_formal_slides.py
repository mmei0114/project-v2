"""Write editable LaTeX tables once the frozen formal inventory is complete."""
from pathlib import Path

from validate_fixed_endpoint import ROOT, read


GEN = Path("slides/generated")


def tabular_rows(name, rows):
    (GEN/f"hybrid_{name}.tex").write_text("".join(
        " & ".join(map(str,row))+r" \\"+"\n" for row in rows))


def number(x,digits=3):
    return f"{x:.{digits}f}" if x is not None else "--"


def pair_row(name,a):
    ci = (",".join(number(x) for x in a["ci95"]) if a["ci95"] else "--")
    return [name,number(a["old"]),number(a["new"]),number(a["difference"]),f"[{ci}]"]


def main():
    report = read(ROOT/"formal-summary.json")
    if not report["complete"]:
        raise SystemExit("Formal comparisons are still in progress.")
    h = report["cohorts"]
    all_,untuned = h["all"],h["untuned"]
    n = all_["expected"]
    keys = ("tuning","frozen_validation","formal_holdout","all")
    names = ("Development, 1--10","Frozen validation, 11--20","Additional datasets, 21--50","All")
    records = []
    for k,name in zip(keys,names):
        c = h[k]
        accepted = f'{c["pass_count"]}/{c["expected"]}'
        ci = "--" if c["ci95"] is None else " to ".join(f"{100*v:.0f}\\%" for v in c["ci95"])
        records.append([name,accepted,ci,f'{c["old_cert"]}/{c["expected"]}'])
    tabular_rows("certification",records)
    a = all_["assessment"]
    tabular_rows("training",[pair_row(name,a[k]) for k,name in [
        ("train_ll","Training log likelihood"),("rel_D","Full covariance error"),
        ("target_dist","PCA target error"),("ari","ARI"),("brier","Brier"),
        ("fixed","Fixed-effect grouping"),("covariance","Covariance grouping")]])
    tabular_rows("test",[pair_row(name,a[k]) for k,name in [
        ("test.ari","ARI"),("test.brier","Brier"),("test.fixed","Fixed-effect grouping"),
        ("test.covariance","Covariance grouping"),("test_logscore","Log score per subject")]])
    costs = all_["costs"]
    tabular_rows("timing",[
        [label,s["n"],number(s["median"],1),number(s["p90"],1)]
        for k,label in (
            ("old_selected_seconds","Archived selected fit"),("old_search_seconds","Archived two-start search"),
            ("new_fit_seconds","Hybrid fit, certified"),("new_audit_seconds","Independent audit, certified"),
            ("new_total_seconds","Hybrid fit and audit, certified"))
        if (s := costs[k])])
    tabular_rows("sensitivity",[
        [name,f'{r["certified"]}/{r["expected"]}',
         number((r["assessment"].get("rel_D") or {}).get("difference")),
         number((r["assessment"].get("covariance") or {}).get("difference"))]
        for name,r in report["sensitivity"].items()])
    old_screen = all_["old_numerical"].get("below common target at Hermite screen",0)
    old_at = all_["old_numerical"].get("meets common numerical target",0)
    macros = {
        "HybridN":n,"HybridCertified":all_["pass_count"],"HybridUntuned":untuned["pass_count"],
        "HybridUntunedN":untuned["expected"],"HybridOldBelow":old_screen,"HybridOldTarget":old_at,
        "HybridNewTarget":all_["new_numerical"],"HybridARI":number(a["ari"]["new"]),
        "HybridCov":number(a["covariance"]["new"]),"HybridARDiff":number(a["ari"]["difference"]),
        "HybridRelDiff":number(a["rel_D"]["difference"]),"HybridBrierDiff":number(a["brier"]["difference"]),
        "HybridLogDiff":number(a["test_logscore"]["difference"]),
        "HybridFitMedian":number((costs["new_fit_seconds"] or {}).get("median"),0),
        "HybridTotalMedian":number((costs["new_total_seconds"] or {}).get("median"),0),
    }
    prefix = "\\newcommand"
    (GEN/"hybrid_stats.tex").write_text("".join(
        f"{prefix}{{\\{k}}}{{{v}}}\n" for k,v in macros.items()))


if __name__=="__main__":
    main()
