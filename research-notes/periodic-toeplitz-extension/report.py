"""Report Period-3/4/5 paired results with exact-zero and certified-only diagnostics."""
from statistics import mean

import numpy as np

from run import CONFIG, METHODS, OLD, PARENT, PHASES, ROOT, dense, digest, location, metadata, module, read, score_with_recall, settings
from study import atomic_json

reference = module("previous_toeplitz_report",PARENT/"report.py")
old_report = reference.old_report
stat,fmt,tbl,vector,ms,gap_row = (getattr(reference,k) for k in ("stat","fmt","tbl","vector","ms","gap_row"))
base_pattern = reference.pattern
SCENARIOS = ("period3","period4","period5")
LABEL = reference.LABEL | {"period4":"Period-4 Toeplitz (0.9)","period5":"Period-5 Toeplitz (0.9)"}
LABELS = LABEL
METRICS = reference.METRICS
REC = reference.REC | {"offdiag_sign_accuracy":"真实非零非对角元素符号准确率",
                       "lag_sign_accuracy":"真实非零副对角线符号准确率 (h>0)"}
REC_COMPARISON = ("full_relative","pca_relative","nonzero_contrast_error","offdiag_sign_accuracy",
                  "lag_sign_accuracy","lag_rmse","lag_correlation","projection")


def pattern(D,truth):
    result = base_pattern(D,truth)
    upper = np.triu_indices(truth.shape[-1],1)
    ds,ts = D[:,upper[0],upper[1]],truth[:,upper[0],upper[1]]
    lag_true = old_report.subdiags(truth)
    lags = range(1,truth.shape[-1])
    result["offdiag_sign_accuracy"] = []
    result["lag_sign_accuracy"] = []
    result["zeros"] = []
    for k,(d,t,tlag,e) in enumerate(zip(ds,ts,lag_true,result["lag"])):
        nz = t!=0
        lag_nz = tlag[1:]!=0
        result["offdiag_sign_accuracy"].append(float(np.mean(np.sign(d[nz])==np.sign(t[nz]))))
        result["lag_sign_accuracy"].append(float(np.mean(np.sign(np.asarray(e[1:])[lag_nz])==np.sign(tlag[1:][lag_nz]))))
        if not np.all(nz):
            z = d[~nz]
            result["zeros"].append(dict(class_id=k+1,n_zero=int(len(z)),n_nonzero=int(nz.sum()),
                zero_mae=float(np.mean(abs(z))),zero_rmse=float(np.sqrt(np.mean(z*z))),
                nonzero_truth_mae=float(np.mean(abs(t[nz]))),
                by_lag={str(h):dict(mean=e[h],mae=float(np.mean(abs(np.diag(D[k],h)))),
                                   rmse=float(np.sqrt(np.mean(np.square(np.diag(D[k],h))))))
                        for h in lags if tlag[h]==0}))
    return result


# Reuse the previous per-fit validation, tables, and the plot-compatible study representation.
reference.pattern = pattern
reference.LABEL = LABEL
reference.REC = REC
reference.location = location


def collect(plan,s):
    reference.CONFIG = PARENT/"config.json" if s=="period3" else CONFIG
    if s=="period3":
        reference.metadata = lambda p,scenario,r: read(location(p,scenario,r)/"fit.json")["meta"]
    else:
        reference.metadata = metadata

    # Specialized null-entry diagnostics are not scalars averaged over four classes.
    def fitted_pattern(d,t):
        return {k:v for k,v in pattern(d,t).items() if k!="zeros"}
    reference.pattern = fitted_pattern
    study = reference.collect(plan,s)
    reference.pattern = pattern
    for r in study["rows"]:
        r["pattern"] = pattern(r["D"],study["truth"])
    return study


def subset_summary(study):
    rows = [r for r in study["rows"] if r["cert"]["certified"]]
    if not rows:
        return {"n":0,"replicates":[]}
    summary = reference.aggregate(study|{"rows":rows})
    return dict(n=len(rows),replicates=[r["rep"] for r in rows],
                metrics=summary["metrics"],latent=summary["latent"],gaps=summary["gaps"],
                recovery=summary["recovery"],zero_recall=summary["zero_recall"])


def zero_recovery(study):
    rows = study["rows"]
    truth = study["truth"]
    values = {
        "PCA target":pattern(study["target"],truth)["zeros"],
        **{f'Fit {r["rep"]}':r["pattern"]["zeros"] for r in rows},
        "Aligned matrix mean":pattern(np.mean([r["D"] for r in rows],axis=0),truth)["zeros"],
    }
    return dict(values=values,
                individual_fit_summary={k:stat([mean(z[k] for z in r["pattern"]["zeros"]) for r in rows])
                                        for k in ("zero_mae","zero_rmse")},
                by_class={
                    str(j):{k:stat([z[k] for r in rows for z in r["pattern"]["zeros"] if z["class_id"]==j])
                            for k in ("zero_mae","zero_rmse")} for j in (1,3)
                })


def write_study(s,study,summary):
    reference.write_study(s,study,summary)
    path = study["path"]
    p = path/"report.md"
    lines = [p.read_text().rstrip(),"","符号指标只比较真实非零的元素或滞后。Period-4 的理论零单独用绝对误差和 RMSE 衡量。"]
    if s=="period4":
        z = summary["zero_recovery"]
        tbl(lines,"Period-4 真实零位置恢复",["来源","类别","严格零数（上三角）","真实非零数",
            "零位置 MAE","零位置 RMSE","真实非零绝对值均值","h=1,3,5,7,9 的有符号估计均值"],
            ([name,r["class_id"],r["n_zero"],r["n_nonzero"],fmt(r["zero_mae"]),fmt(r["zero_rmse"]),
              fmt(r["nonzero_truth_mae"]),vector([v["mean"] for v in r["by_lag"].values()])]
             for name,rows in z["values"].items() for r in rows))
        tbl(lines,"零位置逐滞后误差",["来源","类别","滞后","估计均值","估计绝对值均值","估计 RMSE"],
            ([name,r["class_id"],h,*(fmt(x[k]) for k in ("mean","mae","rmse"))]
             for name,rows in z["values"].items() for r in rows for h,x in r["by_lag"].items()))
        tbl(lines,"零位置误差跨重复汇总",["类别","零位置 MAE 均值 ± SD","零位置 RMSE 均值 ± SD"],
            ([j,ms(z["by_class"][str(j)]["zero_mae"]),ms(z["by_class"][str(j)]["zero_rmse"])] for j in (1,3)))
    certified = summary["certified_only"]
    lines += ["","## 仅认证通过的数据","",
              f'纳入 {certified["n"]}/{len(study["rows"])} 组。重复编号 {certified["replicates"]}。同组 Oracle 随同 MLE 取相同子集。']
    if certified["n"]:
        tbl(lines,"仅认证子集的分类均值与标准差",["集合","方法",*METRICS.values(),"四类召回率"],
            ([p0,LABEL[m],*(ms(certified["metrics"][p0][m][k]) for k in METRICS),
              ", ".join(ms(z) for z in certified["metrics"][p0][m]["recall"])] for p0 in PHASES for m in METHODS))
        tbl(lines,"仅认证子集的恢复",["指标","均值 ± SD"],
            ([REC[k],ms(z)] for k,z in certified["recovery"].items()))
        tbl(lines,"仅认证子集的留出方法差",["比较","ARI 逐组差","均值","SD","描述性区间"],
            ([label,*gap_row(v["ari"])] for label,v in certified["gaps"]["test"].items()))
    p.write_text("\n".join(lines)+"\n")


def pair(studies,a,b):
    lhs,rhs = [studies[s]["rows"] for s in (a,b)]
    if [r["rep"] for r in lhs]!=[r["rep"] for r in rhs]:
        raise ValueError("Pairing does not match.")
    diff = reference.stats_difference
    return dict(metrics={
        p:{m:{k:diff([r["assessment"][p][m][k] for r in lhs],[r["assessment"][p][m][k] for r in rhs])
              for k in METRICS} for m in METHODS} for p in PHASES},
        latent={p:diff([r["latent"][p]["covariance"] for r in lhs],[r["latent"][p]["covariance"] for r in rhs]) for p in PHASES},
        recovery={k:diff([r["parameters"][k] for r in lhs],[r["parameters"][k] for r in rhs]) for k in REC_COMPARISON})


def compare(studies,summary,pairs):
    past = read(ROOT.parent/"toeplitz-pattern-comparison"/"summary.json")
    archive = {**past["historical"],
        **{LABEL[s]:{m:past["studies"][s]["metrics"]["test"][m]["ari"]["mean"] for m in ("mle","pca","full")}
           for s in ("original","enhanced")}}
    lines = ["# Period-4 与 Period-5 Toeplitz 配对 pilot","",
             "逐组结果见 [Period-4](../period4-toeplitz-pilot/report.md) 与 [Period-5](../period5-toeplitz-pilot/report.md)。"
             "两种新场景与已归档的 Period-3 共用训练、独立留出、潜类、基础正态数和 Bernoulli 均匀数。"]
    tbl(lines,"留出四分类 ARI",["场景","MLE","PCA Oracle","Full Oracle"],
        [[s,*(fmt(v[m]) for m in ("mle","pca","full"))] for s,v in archive.items()] +
        [[LABEL[s],*(fmt(v["metrics"]["test"][m]["ari"]["mean"]) for m in ("mle","pca","full"))] for s,v in summary.items()])
    tbl(lines,"协方差恢复与类别遗漏",["场景","MLE 协方差分组准确率",*(REC[k] for k in REC_COMPARISON),
            "PCA 减 MLE 留出 ARI","终点认证","MLE 留出零召回"],
         ([LABEL[s],fmt(v["metrics"]["test"]["mle"]["covariance"]["mean"]),*(fmt(v["recovery"][k]["mean"]) for k in REC_COMPARISON),
           fmt(v["gaps"]["test"]["pca−mle"]["ari"]["mean"]),f'{v["certified"]}/3',
           ", ".join(f"组 {r} 类 {classes}" for r,p,m,classes in v["zero_recall"] if p=="test" and m=="mle") or "无"]
          for s,v in summary.items()))
    tbl(lines,"协方差 A 与 B 分别恢复",["场景","组","曲线 RMSE","曲线相关","非零滞后符号","非零元素符号"],
        ([LABEL[s],g,*(ms(z[k]) for k in ("lag_rmse","lag_correlation","lag_sign_accuracy","offdiag_sign_accuracy"))]
         for s,v in summary.items() for g,z in v["pattern_by_covariance_group"].items()))
    tbl(lines,"留出分类参照",["场景","方法","ARI","协方差分组准确率","固定效应分组准确率","Brier","每人对数得分"],
        ([LABEL[s],LABEL[m],*(ms(v["metrics"]["test"][m][k]) for k in ("ari","covariance","fixed","brier","log_per_subject"))]
         for s,v in summary.items() for m in METHODS))
    tbl(lines,"真实随机效应 Oracle",["场景","训练协方差准确率","留出协方差准确率"],
        ([LABEL[s],*(ms(v["latent"][p]["covariance"]) for p in PHASES)] for s,v in summary.items()))
    tbl(lines,"设计核验",["场景","真矩阵 Frobenius 距离","最小特征值 A/B","条件数 A/B","前四累计解释率 A/B",
                           "主角（度）","两固定效应组的最大单访视概率差"],
        ([LABEL[s],fmt(d["frobenius_distance"]),vector(d["min_eigenvalues"]),vector(d["condition_numbers"]),
          vector([r[3] for r in d["cumulative_fraction"]]),vector(d["leading_angles_deg"],2),vector(d["marginal_ab_max_by_fixed"])]
         for s,x in studies.items() for d in (x["design"],)))
    tbl(lines,"同种子跨场景配对分类差",["场景差","集合","方法","指标","逐组差","均值","SD","描述性区间"],
        ([label,p,LABEL[m],METRICS[k],*gap_row(z)] for label,v in pairs.items() for p,t in v["metrics"].items()
         for m,u in t.items() for k,z in u.items()))
    tbl(lines,"同种子跨场景配对恢复差",["场景差","指标","逐组差","均值","SD","描述性区间"],
        ([label,REC[k],*gap_row(z)] for label,v in pairs.items() for k,z in v["recovery"].items()))
    tbl(lines,"同组 Oracle 与 MLE 留出差距",["场景","方法差","指标","逐组差","均值","SD","描述性区间"],
        ([LABEL[s],label,METRICS[k],*gap_row(z[k])] for s,v in summary.items() for label,z in v["gaps"]["test"].items()
         for k in ("ari","covariance","brier","log_per_subject")))
    tbl(lines,"仅认证通过的留出比较",["场景","认证组","MLE ARI","PCA ARI","Full ARI","MLE 满秩误差","PCA 减 MLE ARI"],
        ([LABEL[s],v["certified_only"]["replicates"],
          *([*(ms(v["certified_only"]["metrics"]["test"][m]["ari"]) for m in ("mle","pca","full")),
             ms(v["certified_only"]["recovery"]["full_relative"]),ms(v["certified_only"]["gaps"]["test"]["pca−mle"]["ari"])]
            if v["certified_only"]["n"] else ["—"]*5)] for s,v in summary.items()))
    lines += ["","配对区间基于三次重复，仅作描述。Oracle 对应特定的 MAP 分类规则，其 ARI 可以在个别样本低于 MLE。",
              "乘积边际参照使用不同的联合分布假设，差值不能分离纵向相关的因果贡献。终点认证只针对单次初始化后的局部拟合。"]
    if (ROOT/"conclusions.md").exists():
        lines += ["",(ROOT/"conclusions.md").read_text().strip()]
    if (ROOT/"figures/comparison.png").exists():
        lines += ["","![三个周期场景对比](figures/comparison.png)",
                  "大点为均值，误差线为样本标准差，小点为逐组结果。"]
    (ROOT/"report.md").write_text("\n".join(lines)+"\n")
    atomic_json(ROOT/"summary.json",dict(studies=summary,pairs=pairs,historical=archive))


def main():
    plan,*_=settings()
    studies = {s:collect(plan,s) for s in SCENARIOS}
    summary = {s:reference.aggregate(x)|{"certified_only":subset_summary(x)} for s,x in studies.items()}
    summary["period4"]["zero_recovery"] = zero_recovery(studies["period4"])
    for s in SCENARIOS[1:]:
        write_study(s,studies[s],summary[s])
    pairs = {f"{a}−{b}":pair(studies,a,b) for a,b in (("period4","period3"),("period5","period3"),("period4","period5"))}
    compare(studies,summary,pairs)
    print({s:v["certified"] for s,v in summary.items()},flush=True)


if __name__=="__main__":
    main()
