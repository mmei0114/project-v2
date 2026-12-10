"""Aggregate completed experiments and generate vector exhibits and Beamer tables."""
import json
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.special import expit, roots_hermitenorm
from scipy.stats import t

from model import design, loadings, truth

COLORS = ["#007E80", "#CA8743", "#355878", "#A95767"]
INK = "#112F40"
plt.rcParams.update({"font.family":"DejaVu Sans","text.color":INK,"axes.labelcolor":INK,
                     "axes.titleweight":"bold","axes.spines.top":False,
                     "axes.spines.right":False,"axes.grid":False,"pdf.fonttype":42,
                     "font.size":10, "figure.dpi":135})
OUT = Path("figures")
TEX = Path("slides/generated")


def save(fig,name):
    fig.savefig(OUT/(name+".pdf"), bbox_inches="tight", pad_inches=.08)
    plt.close(fig)


def mean(rows, f):
    a = np.array([v for row in rows if (v:=f(row)) is not None], dtype=float)
    return float(a.mean()) if len(a) else None


def interval(values):
    a = np.array(values, dtype=float)
    m = float(a.mean())
    sd = float(a.std(ddof=1)) if len(a)>1 else None
    return dict(mean=m, sd=sd, halfwidth=sd*t.ppf(.975,len(a)-1)/np.sqrt(len(a))
                if sd is not None else None, n=len(a))


def fmt(x, digits=3):
    return "--" if x is None else f"{x:.{digits}f}"


def tex(name, rows):
    (TEX/(name+".tex")).write_text("\n".join(" & ".join(map(str,row))+" \\\\" for row in rows)+"\n")


def best(run):
    return run["starts"][run["selected"]]


def dgp_figures():
    p = truth(10)
    ts = (np.arange(50)+.37)/50
    x = design(ts,10)
    z = x[:,:10]
    c = z@p.D@z.T
    xx, ww = roots_hermitenorm(48)
    e = p.beta@x.T
    mean_y = (expit(e[...,None]+np.sqrt(np.diagonal(c,axis1=-2,axis2=-1))[...,None]*xx)
              *ww/np.sqrt(2*np.pi)).sum(-1)
    f, ax = plt.subplots(1,2,figsize=(9.9,3.05),layout="constrained")
    for k in (0,2):
        ax[0].plot(ts,mean_y[k],lw=2,color=COLORS[k],label=f"Classes {k+1} and {k+2}")
    ax[0].set(xlabel="Scaled time",ylabel="Marginal event probability",ylim=(.22,.68))
    ax[0].legend(frameon=False,fontsize=9)
    lag = np.linspace(0,.65,200)
    for k, cc in enumerate(COLORS[:2]):
        pk = p.D[k].diagonal()[::2]
        v = 2*np.cos(2*np.pi*lag[:,None]*np.arange(1,6))@pk
        ax[1].plot(lag,v,lw=2,color=cc,label=f"Covariance group {'AB'[k]}")
    ax[1].set(xlabel="Time lag",ylabel="Latent covariance")
    ax[1].legend(frameon=False,fontsize=9)
    save(f,"design")
    f, axes = plt.subplots(1,3,figsize=(9.5,2.75),layout="constrained")
    for ax, scenario in zip(axes,("main","eigenvalue","tail")):
        local = truth(10,scenario)
        for i, style in enumerate(("-", "--")):
            ax.plot(np.arange(1,6),local.D[i].diagonal()[::2],style,marker="o",lw=2,
                    color=COLORS[i],label="AB"[i])
        ax.set(title={"main":"Eigenvector exchange","eigenvalue":"Eigenvalue redistribution",
                      "tail":"Trailing directions"}[scenario],xlabel="Harmonic pair",ylim=(0,1.22),
               xticks=np.arange(1,6))
    axes[0].set_ylabel("Variance per coefficient")
    axes[0].legend(frameon=False,fontsize=9)
    save(f,"contrasts")


def confusion(primary):
    mats = [sum(np.array(r[k]["confusion"]) for r in primary)
            for k in ("oracle_full","oracle_rank","metrics")]
    f, axes = plt.subplots(1,3,figsize=(9.7,3.1),layout="constrained")
    for ax, count, title in zip(axes,mats,("Full covariance oracle","Rank-4 oracle","Adaptive MCEM")):
        a = count/count.sum(1,keepdims=True)
        ax.imshow(a,vmin=0,vmax=1,cmap="GnBu",interpolation="nearest")
        for i,j in np.ndindex(a.shape):
            ax.text(j,i,f"{100*a[i,j]:.0f}",ha="center",va="center",
                    color="white" if a[i,j]>.62 else INK,fontsize=10)
        ax.set(title=title,xticks=range(4),yticks=range(4),xticklabels=range(1,5),
               yticklabels=range(1,5),xlabel="Predicted class")
        for sp in ax.spines.values():
            sp.set_visible(False)
    axes[0].set_ylabel("True class")
    save(f,"confusion")
    return mats


def covariance_figures(rep):
    true = np.array(rep["true_D"])
    A = loadings(true,4)
    best4 = A@A.swapaxes(-1,-2)
    est = np.array(rep["metrics"]["D"])
    f, axes = plt.subplots(3,4,figsize=(8.4,4.8),layout="constrained")
    bound = max(abs(a).max() for a in (true,best4,est))
    for i,(layer,name) in enumerate(zip((true,best4,est),("Full truth","PCA target","Estimated"))):
        for j in range(4):
            ax = axes[i,j]
            im = ax.imshow(layer[j],vmin=-bound,vmax=bound,cmap="RdBu_r",interpolation="nearest")
            ax.set(xticks=[],yticks=[])
            if i==0:
                ax.set_title(f"Class {j+1}",color=COLORS[j])
            if j==0:
                ax.set_ylabel(name)
    f.colorbar(im,ax=axes, shrink=.88,label="Coefficient covariance")
    save(f,"heatmaps")
    f, axes = plt.subplots(1,4,figsize=(10.0,2.6),layout="constrained")
    for k, ax in enumerate(axes):
        ax.plot(range(1,11),np.linalg.eigvalsh(true[k])[::-1],lw=2,color=COLORS[k],label="Full truth")
        ax.plot(range(1,11),np.linalg.eigvalsh(est[k])[::-1],ls="--",marker="o",
                ms=3,color=INK,label="Estimate")
        ax.axvline(4.5,color="#aaaaaa",lw=.8)
        ax.set(title=f"Class {k+1}",xlabel="Eigenvalue index",ylim=(-.06,1.65),
               xticks=[1,4,7,10])
    axes[0].set_ylabel("Eigenvalue")
    axes[0].legend(frameon=False,fontsize=8)
    save(f,"spectrum")


def outer_figure(rep):
    f, a = plt.subplots(1,3,figsize=(10.1,3.1),layout="constrained")
    for i,row in enumerate(rep["starts"]):
        accepted = [r for r in row["history"] if r["accepted"]]
        qs = np.array(row["trace"])
        if len(qs):
            a[0].plot(qs[:,0],qs[:,1]-qs[0,1],"-o",ms=3,color=COLORS[i],label=f"Start {i+1}")
        h = row["history"]
        a[1].plot(range(1,len(h)+1),[r["draws"] for r in h],"-",color=COLORS[i],lw=2)
        a[2].plot([r["iteration"] for r in accepted],[r["dchange"] for r in accepted],
                  "-o",ms=3,color=COLORS[i])
    a[0].legend(frameon=False,fontsize=8)
    a[0].set(xlabel="Accepted iterations",ylabel="Log likelihood gain from start")
    a[1].set(xlabel="Attempt",ylabel="Draws per subject per chain",yticks=[12,24,48])
    a[2].set(xlabel="Accepted iteration",ylabel="Largest relative change in D",yscale="log")
    a[2].axhline(.025,ls="--",lw=1,color="#888888")
    save(f,"outer")


def oracle_curve():
    path = Path("results/oracle-rank-curve.json")
    if not path.exists():
        return
    rows = json.loads(path.read_text())
    f, axes = plt.subplots(1,2,figsize=(8.7,2.75),layout="constrained")
    for index, scenario in enumerate(("main","tail")):
        subset = [r for r in rows if r["scenario"]==scenario]
        ranks = sorted({r["rank"] for r in subset})
        line = lambda m: [np.mean([r[m] for r in subset if r["rank"]==rank]) for rank in ranks]
        label = "Primary" if scenario=="main" else "Tail contrast"
        for ax,key in zip(axes,("retained_variance","covariance")):
            ax.plot(ranks,line(key),"-o",color=COLORS[index],lw=2,label=label)
            ax.set(xlabel="Retained rank",xticks=ranks)
    axes[0].set_ylabel("Fraction of variance retained")
    axes[1].set(ylabel="Oracle covariance-group accuracy",ylim=(.44,.91))
    axes[1].axhline(.5,ls="--",lw=.9,color="#888888")
    axes[0].legend(frameon=False,fontsize=9)
    save(f,"oracle-rank-curve")


def inner_figure(rep):
    d = rep.get("diagnostics",[])
    if not d:
        return
    cols = len(d[0]["traces"])
    f, axes = plt.subplots(2,cols,figsize=(9.9,4.25),layout="constrained",sharex=True)
    for i, stage in enumerate(d):
        for j,(name,tr) in enumerate(stage["traces"].items()):
            ax = axes[i,j]
            for chain in tr["score"]:
                ax.plot(chain,lw=.75,alpha=.75)
            ax.set(xlabel="Retained sweep" if i==1 else "",ylabel="First score coordinate" if j==0 else "",
                   title=("Initial" if i==0 else "Final")+" fit · "+name)
    save(f,"inner")


def choose(results, key):
    return sorted((r for r in results if r["method"]==key and r["scenario"]=="main"),
                  key=lambda r:r["replicate"])


SENS_DISPLAY = {
 "main":"Primary", "n100":"$n=100$", "n1000":"$n=1000$", "T10":"$T=10$",
 "T20":"$T=20$", "q6":"$q=6$", "q20":"$q=20$", "r2":"$r=2$", "r6":"$r=6$",
 "r8":"$r=8$", "fullfit":"Full rank", "K3":"$K=3$", "K5":"$K=5$",
 "hard":"Smaller $\\delta_\\beta$", "easy":"Larger $\\delta_\\beta$",
 "lowvar":"Variance $\\times0.5$", "highvar":"Variance $\\times1.5$",
 "weakcov":"Weaker covariance", "slow":"Slower decay",
 "eigenvalue":"Eigenvalues", "tail":"Tail only",
 "irregular":"Irregular visits", "poisson":"Poisson", "nb":"Neg. binomial"
}


def build():
    OUT.mkdir(exist_ok=True)
    TEX.mkdir(exist_ok=True)
    results = [json.loads(p.read_text()) for p in sorted(Path("results/runs").glob("*.json"))]
    primary = choose(results,"mcem")
    if not primary:
        raise SystemExit("No primary results.")
    config = json.loads(Path("configs/study.json").read_text())
    rec_groups = lambda scenario: [r for r in results if r["method"]=="mcem" and r["scenario"]==scenario]
    pm = primary[0]
    independent_diag = Path("results/kernel-diagnostics.json")
    if independent_diag.exists():
        pm["diagnostics"] = json.loads(independent_diag.read_text())
    for plot in (covariance_figures,outer_figure,inner_figure):
        plot(pm)
    dgp_figures()
    oracle_curve()
    confs = confusion(primary)
    cols = ("ari","accuracy","fixed","covariance","brier")
    names = {"oracle_full":"Full oracle","oracle_rank":"Rank-4 oracle","metrics":"Adaptive MCEM"}
    summ = {}
    rows = []
    for key,name in names.items():
        summary = {m:interval([r[key][m] for r in primary]) for m in cols}
        summ[key] = summary
        rows.append([name]+[fmt(summary[m]["mean"]) for m in cols])
    tex("primary",rows)
    a = summ["metrics"]["ari"]
    stats = {"MainN":len(primary),"MainARI":fmt(a["mean"]),"MainARICI":fmt(a["halfwidth"]),
             "MainFixed":fmt(summ["metrics"]["fixed"]["mean"]),
             "MainCov":fmt(summ["metrics"]["covariance"]["mean"]),
             "MainOracleCov":fmt(summ["oracle_full"]["covariance"]["mean"]),
             "MainOracleARI":fmt(summ["oracle_full"]["ari"]["mean"]),
             "FitConverged":sum(best(r)["converged"] for r in primary),
             "MainMisclass":fmt(mean(primary,lambda r:r["metrics"]["misclassification"])),
             "MainHeldoutARI":fmt(mean(primary,lambda r:r["metrics"]["test"]["ari"])),
             "MainHeldoutLog":fmt(mean(primary,lambda r:r["metrics"]["test_logscore"]),2),
             "MainGradient":fmt(float(np.median([best(r)["stationarity"] for r in primary])),4),
             "RepGap":fmt(float(np.median([abs(r["starts"][0]["likelihood"]-
                                              r["starts"][1]["likelihood"]) for r in primary])),1),
             "TraceInit":pm["replicate"]+1}
    for status, macro in (("ascent unresolved","AscentUnresolved"),("iteration limit","IterLimit"),
                          ("stable candidate","StableCandidate"),("component collapse","Collapse")):
        stats[macro] = sum(best(r)["status"] == status for r in primary)
    recovery = {}
    rec = []
    for k in range(4):
        fields = ["rel_D","truncation","target_dist","longitudinal","subspace"]
        recovery[k+1] = {}
        for fld in fields:
            v = [r["metrics"]["covariance_recovery"][k][fld] for r in primary]
            recovery[k+1][fld] = interval([w for w in v if w is not None])
        rec.append([str(k+1)]+[fmt(recovery[k+1][fld]["mean"]) for fld in fields])
    tex("recovery",rec)
    b = np.array([r["metrics"]["beta_error"] for r in primary])
    p = np.array([r["metrics"]["pi_error"] for r in primary])
    coefficients = dict(beta_bias=b.mean(0).tolist(),beta_sd=b.std(0,ddof=1).tolist(),
                        beta_rmse=np.sqrt((b*b).mean(0)).tolist(),pi_bias=p.mean(0).tolist(),
                        pi_sd=p.std(0,ddof=1).tolist(),pi_rmse=np.sqrt((p*p).mean(0)).tolist())
    tex("parameter",[[k+1,fmt(np.linalg.norm(b.mean(0)[k])/np.sqrt(b.shape[-1])),
                      fmt(np.sqrt((b[:,k]**2).mean())),fmt(np.mean(b[:,k].std(0,ddof=1))),
                      fmt(p[:,k].mean()),fmt(np.sqrt((p[:,k]**2).mean())),fmt(p[:,k].std(ddof=1))]
                      for k in range(4)])
    summ["covariance_recovery"], summ["parameters"] = recovery, coefficients
    summ["main_confusions"] = [a.tolist() for a in confs]
    summ["selected_status"] = dict(Counter(best(r)["status"] for r in primary))
    summ["selected_and_all_starts"] = [r["starts"] for r in primary]
    summ["paired_primary"] = {}
    for metric in cols:
        summ["paired_primary"][metric] = {
            "full_minus_pca": interval([r["oracle_full"][metric]-r["oracle_rank"][metric]
                                        for r in primary]),
            "full_minus_estimated": interval([r["oracle_full"][metric]-r["metrics"][metric]
                                              for r in primary])}
    summ["sensitivity"] = {}
    display = [(k,v) for k,v in SENS_DISPLAY.items()]
    sensitivity = []
    for key, name in display:
        rows = rec_groups(key)
        # Pair sensitivity contrasts on the same replicate IDs as the scenario.
        if key=="main":
            rows = rows[:config["sensitivity_reps"]]
        block = dict(n=len(rows))
        if rows:
            for index, metric in (("ari","ari"),("fixed","fixed"),("cov","covariance"),
                                  ("rel_D","rel_D"),("subspace","subspace"),
                                  ("score","test_logscore"),("bic","bic")):
                block[index] = mean(rows,lambda r:r["metrics"].get(metric))
            block["oracle_ari"] = mean(rows,lambda r:r["oracle_full"]["ari"])
            block["oracle_cov"] = mean(rows,lambda r:r["oracle_full"]["covariance"])
            block["oracle_rank_cov"] = mean(rows,lambda r:r["oracle_rank"]["covariance"])
            block["time"] = mean(rows,lambda r:r["fit_runtime"])
            block["stable"] = sum(best(r)["converged"] for r in rows)
            for k in ("metrics","oracle_full","oracle_rank"):
                block[k] = {m:interval(values) for m in ("ari","fixed","covariance","rel_D")
                            if (values:=[r[k][m] for r in rows if r[k].get(m) is not None])}
        summ["sensitivity"][key] = block
        sensitivity.append([name,len(rows)]+[fmt(block.get(m)) for m in
                           ("ari","oracle_ari","fixed","cov","rel_D")])
    tex("sens_size",sensitivity[:7])
    tex("sens_rank",sensitivity[7:13])
    tex("sens_shape",[sensitivity[i] for i in [0,*range(13,21)]])
    tex("sens_family",[sensitivity[i] for i in [0,*range(21,len(sensitivity))]])
    rank_rows = []
    for key in ("r2","main","r6","r8","fullfit","K3","K5"):
        block = summ["sensitivity"][key]
        rank_rows.append([SENS_DISPLAY[key],fmt(block.get("bic"),1),fmt(block.get("score"),2),
                          fmt(block.get("rel_D")),fmt(block.get("time"),1),block.get("stable",0)])
    tex("rank_quality",rank_rows)
    tail = summ["sensitivity"]["tail"]
    stats.update(TailOracleCov=fmt(tail.get("oracle_cov")),
                 TailRankCov=fmt(tail.get("oracle_rank_cov")),TailFitCov=fmt(tail.get("cov")),
                 TailN=tail["n"])
    comparative = []
    summ["comparison"] = {}
    common_count = config["comparison_reps"]
    common = primary[:common_count]
    for method,label in (("mcem","Adaptive + RB"),("fixed","Fixed budget"),("raw","Raw labels"),
                         ("prior","Prior proposal"),("vb","VB ($0.65$)"),("vb_tight","VB ($0.35$)")):
        group = common if method=="mcem" else choose(results,method)
        q = dict(n=len(group))
        if group:
            q.update(ari=mean(group,lambda r:r["metrics"]["ari"]),
                     rel_D=mean(group,lambda r:r["metrics"]["rel_D"]),
                     test=mean(group,lambda r:r["metrics"]["test_logscore"]),
                     time=mean(group,lambda r:r["fit_runtime"]))
            if method.startswith("vb"):
                q.update(local_gap=mean(group,lambda r:r["variational"]["local_gap_nats"]),
                         q_mae=mean(group,lambda r:r["variational"]["local_membership_mae"]),
                         **{f"{a}_{b}":mean(group,lambda r:r["intervals"][a][b])
                            for a in ("beta","pi","D_full","D_pca") for b in ("coverage","width")})
            else:
                q.update(mcse=mean(group,lambda r:best(r)["history"][-1]["mcse"]),
                         draws=mean(group,lambda r:sum(h["total_samples"] for h in r["starts"])),
                         converged=sum(best(r)["converged"] for r in group),
                         accepts=mean(group,lambda r:float(np.mean([h["acceptance"] for h in best(r)["history"]]))),
                         iterations=mean(group,lambda r:sum(h["accepted"] for h in best(r)["history"])))
        comparative.append([label,len(group),fmt(q.get("ari")),fmt(q.get("rel_D")),
                            fmt(q.get("test"),2),fmt(q.get("time"),1)])
        summ["comparison"][method] = q
    tex("ablation",comparative[:4])
    tex("vb_comparison",[comparative[0]]+comparative[4:])
    tex("ablation_mc",[[label,fmt(m.get("accepts")),fmt(m.get("iterations"),1),
                       fmt(m.get("draws"),0),fmt(m.get("mcse"),2),m.get("converged",0)]
                      for label,m in zip([a[0] for a in comparative[:4]],list(summ["comparison"].values())[:4])])
    tex("vb_intervals",[[lab,fmt(q.get("beta_coverage")),fmt(q.get("beta_width")),
                         fmt(q.get("pi_coverage")),fmt(q.get("pi_width")),
                         fmt(q.get("D_full_coverage")),fmt(q.get("D_pca_coverage"))]
                        for lab,q in zip([a[0] for a in comparative[4:]],list(summ["comparison"].values())[4:])])
    stats["VBGap"]=fmt(summ["comparison"]["vb"].get("local_gap"))
    stats["VBMAE"]=fmt(summ["comparison"]["vb"].get("q_mae"))
    stats["VBWidth"]=fmt(summ["comparison"]["vb"].get("D_pca_width"))
    vc = choose(results,"vb")
    if vc:
        f, ax = plt.subplots(figsize=(5.5,2.45),layout="constrained")
        e = np.array(vc[0]["variational"]["trace"])
        ax.plot(e[:,0],e[:,1],"-o",color=COLORS[0],ms=3)
        ax.set(xlabel="Adam steps",ylabel="ELBO per subject (nats)")
        save(f,"elbo")
    diag = [row for stage in pm.get("diagnostics",[]) for row in stage["rows"]]
    if diag:
        ee = []
        protocols = list(dict.fromkeys(row["proposal"] for row in diag))
        sampler_rows = []
        for stage in ("initial","final"):
            for prop in protocols:
                subset = [r for r in diag if r["stage"]==stage and r["proposal"]==prop]
                sampler_rows.append([stage,prop]+[fmt(mean(subset,lambda r:r[key]))
                                    for key in ("acceptance","switches","joint")])
                for est in ("raw","rb","score"):
                    sub = [r for r in subset if r["estimator"]==est]
                    valid = [r["rhat"] for r in sub if r["rhat"] is not None]
                    high = max(valid) if valid else None
                    display_rhat = "$>100$" if high is not None and high>100 else fmt(high)
                    ee.append([stage,prop,est,display_rhat,
                               fmt(mean(sub,lambda r:r["ess_per_sec"]),1),
                               fmt(mean(sub,lambda r:r["mcse"]),4),
                               fmt(mean(sub,lambda r:abs(r["mean"]-r["reference"])),4)])
        for i, stage in enumerate(("initial","final")):
            tex(f"inner_{stage}",ee[i*3*len(protocols):(i+1)*3*len(protocols)])
        tex("samplers",sampler_rows)
        summ["sampler_diagnostics"] = diag
        for prop, macro in (("prior","Prior"),("conditional t","Informed"),
                            ("informed+block","Blocked")):
            current = [d for d in diag if d["stage"]=="final" and d["proposal"]==prop
                       and d["estimator"]=="score"]
            stats[macro+"Acc"] = fmt(mean(current,lambda r:r["acceptance"]))
            stats[macro+"Switch"] = fmt(mean(current,lambda r:r["switches"]))
    pilot = json.loads(Path("results/pilot.json").read_text())
    tex("pilot",[[r["seed"],str(r["settings"].get("delta")),fmt(r["y_mean"]),fmt(r["accuracy"]),
                  fmt(r["fixed"]),fmt(r["covariance"])] for r in pilot[:3]])
    tex("pilot_count",[[lab,fmt(r["y_mean"],2),fmt(r["y_var"],2),fmt(r["zero_fraction"]),
                         fmt(r["max_y"],0),fmt(r["accuracy"])]
                       for lab,r in zip(["Bernoulli","Poisson","Neg. binomial"],[pilot[i] for i in (1,5,6)])])
    if "mean_log_ratio" in pilot[1]:
        stats["PilotCovRatio"], stats["PilotFixedRatio"] = map(fmt,pilot[1]["mean_log_ratio"])
        stats["PilotCovRatioSE"], stats["PilotFixedRatioSE"] = map(fmt,pilot[1]["se_log_ratio"])
    audit = []
    for row in results:
        if row["replicate"]==0 and row["method"]=="mcem" and "qmc_mae" in row["oracle_full"]:
            for key, tag in (("oracle_full","Full"),("oracle_rank","PCA")):
                r = row[key]
                audit.append([SENS_DISPLAY[row["scenario"]],tag,fmt(r["ess_min"],0),
                              fmt(r["qmc_mae"],5),fmt(r["qmc_disagree"],4),
                              fmt(r["qmc_dll_per_subject"],4)])
    tex("oracle_audit",audit)
    continuation = []
    for file in sorted(Path("results").glob("continuation-*.json")):
        post = json.loads(file.read_text())
        pre = primary[post["replicate"]]
        old, new = best(pre), post["trace"]
        continuation.append([pre["replicate"]+1,fmt(new["likelihood"]-old["likelihood"],2),
                             fmt(old["stationarity"],4),fmt(new["stationarity"],4),
                             sum(h["accepted"] for h in new["history"]),
                             fmt(post["elapsed"],1),new["status"]])
    tex("continuation",continuation)
    summ["continuation"] = continuation
    (TEX/"stats.tex").write_text("\n".join(
        "\\newcommand{\\%s}{%s}" % (k,v) for k,v in stats.items())+"\n")
    Path("results/summary.json").write_text(json.dumps(summ,indent=2,allow_nan=False)+"\n")
    print(f"Aggregated {len(results)} successful jobs with {len(primary)} independent main replicates.")


if __name__=="__main__":
    build()
