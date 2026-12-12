"""Build the Oracle report, with paired effects and every confusion matrix."""
from collections import Counter
from statistics import mean, stdev

import numpy as np
from scipy.stats import t

from run import LABELS, ROOT, config, read
from study import atomic_json

METRICS={"latent":("covariance_ari","covariance_accuracy","max_posterior","entropy","brier"),
         "full":("ari","accuracy","covariance_ari","covariance_accuracy","fixed","max_posterior","entropy","brier","covariance_brier"),
         "pca":("ari","accuracy","covariance_ari","covariance_accuracy","fixed","max_posterior","entropy","brier","covariance_brier")}
NAMES={"ari":"四类 ARI","accuracy":"四类准确率","covariance_ari":"协方差组 ARI","covariance_accuracy":"协方差组准确率",
       "fixed":"固定效应组准确率","max_posterior":"平均最大后验","entropy":"平均熵 (nats)","brier":"Brier","covariance_brier":"协方差组 Brier"}
PAIRS=("BA","CA","DA","DB","DC")


def desc(values):
    avg=mean(values)
    sd=stdev(values) if len(values)>1 else None
    radius=float(t.ppf(.975,len(values)-1)*sd/np.sqrt(len(values))) if sd is not None else None
    return dict(mean=avg,sd=sd,n=len(values),ci95=[avg-radius,avg+radius] if radius is not None else None,
                positive=sum(v>0 for v in values),negative=sum(v<0 for v in values))


def table(lines,title,headers,rows):
    lines.extend(["",f"## {title}","","| "+" | ".join(headers)+" |","|"+"|".join("---" for _ in headers)+"|"])
    lines.extend("| "+" | ".join(map(str,r))+" |" for r in rows)


def fmt(x):
    return f"{x:.4f}"


def matrix(x):
    return " / ".join(", ".join(map(str,r)) for r in x)


def audit_summary(rows,kind):
    a=[row["precision"][kind] for row in rows]
    metrics=[v for x in a for v in x["history"][-1]["checks"].values()]
    return dict(passed=sum(x["passed"] for x in a),attempted=len(a),
                budgets=dict(Counter(x.get("chosen_power",x.get("chosen_hermite")) for x in a)),
                max_mean_p_diff=max(x["mean_abs_probability_difference"] for x in metrics),
                max_p_diff=max(x["max_abs_probability_difference"] for x in metrics),
                max_map_disagreement=max(x["map_disagreement"] for x in metrics),
                max_ll_diff_per_subject=max(x["absolute_ll_difference_per_subject"] for x in metrics))


def main():
    cfg=config()
    design=read(ROOT/"design.json")["scenarios"]
    rows={k:[] for k in LABELS}
    for i,_ in enumerate(cfg["seeds"],1):
        group=[read(ROOT/f"rep-{i:02d}"/f"{k}.json") for k in LABELS]
        for key in ("matched_label_sha256","gaussian_sha256","uniform_sha256","config_sha256"):
            if len({x[key] for x in group})!=1:
                raise ValueError(f"Unpaired records for {key}, replicate {i}.")
        for k,x in zip(rows,group):
            extra=ROOT/f"rep-{i:02d}"/f"{k}-full-recheck.json"
            if extra.is_file():
                more=read(extra)
                x["full"]=more["full"]
                x["precision"]["full"]=dict(x["precision"]["full"],passed=more["passed"],
                    chosen_power=more["chosen_power"],history=x["precision"]["full"]["history"]+more["history"])
                x["seconds"]+=sum(z["seconds"] for h in more["history"] for z in h["runs"])
                x["full_rechecked"]=True
            rows[k].append(x)
    means={k:{m:{key:desc([r[m][key] for r in g]) for key in keys} for m,keys in METRICS.items()} for k,g in rows.items()}
    paired={f"{a}−{b}":{m:{key:desc([r[m][key]-s[m][key] for r,s in zip(rows[a],rows[b])])
                           for key in keys} for m,keys in METRICS.items()} for a,b in PAIRS}
    interaction={m:{key:desc([d[m][key]-b[m][key]-c[m][key]+a[m][key]
                              for a,b,c,d in zip(*(rows[k] for k in "ABCD"))]) for key in keys}
                 for m,keys in METRICS.items()}
    full_pca={k:{key:desc([x["pca"][key]-x["full"][key] for x in g]) for key in METRICS["full"]} for k,g in rows.items()}
    flat=[r for g in rows.values() for r in g]
    numerics={k:{m:audit_summary(g,m) for m in ("full","pca")} for k,g in rows.items()}
    atomic_json(ROOT/"summary.json",dict(design=design,means=means,paired=paired,interaction=interaction,pca_minus_full=full_pca,
                                         integration=numerics,results=len(flat),total_worker_seconds=sum(x["seconds"] for x in flat)))
    lines=["# 协方差可分性与 Oracle 表现", "", "第一阶段包含四场景、五个预先指定配对种子和 20 份各含 400 人的数据。没有 MLE 重拟合。", "",
           "保留原始 β、π、X、Z 和全秩数据生成过程。两组协方差在每个场景中同谱等迹。所有协方差的总方差约为 3.941421，单时点条件响应边际在所有场景之间一致。",
           "协方差组和固定效应组预测分别把对应四类后验相加再取 MAP。潜在效应 Oracle 只做协方差二分类。",
           "[数学推导](../../theory/covariance-separability-oracle.md) · [实验配置](../../research-notes/covariance-separability/config.json)"]
    table(lines,"真实协方差谱与单时点检查",["场景","组 A 配对谱","组 B 配对谱","迹","最小特征值","λ4−λ5","最大单访视方差差异","同固定效应组最大边际概率差"],
          ([k,*[", ".join(f"{v:.8f}" for v in h) for h in x["pair_spectra"]],f'{x["trace"]:.10f}',fmt(x["min_eigenvalue"]),
            fmt(min(x["gap"])),f'{x["original_variance_max_diff"]:.1e}',f'{x["within_beta_probability_max_diff"]:.1e}'] for k,x in design.items()))
    table(lines,"潜在高斯距离和纵向协方差差异",["场景","Frobenius","平均对称 KL","Bhattacharyya","四个主角 (°)","PCA 解释比例","纵向非对角 RMSE","最大绝对纵向差"],
          ([k,fmt(x["frobenius"]),fmt(x["symmetric_kl_average"]),fmt(x["bhattacharyya"]),
            ", ".join(f"{a:.0f}" for a in x["principal_angles_deg"]),fmt(x["pca_explained"][0]),fmt(x["longitudinal_offdiag_rmse"]),fmt(x["longitudinal_max_abs"])] for k,x in design.items()))
    table(lines,"潜在纵向协方差函数组间差 (A 减 B)",["滞后 τ",*LABELS],
          ([f"{lag:.2f}",*(fmt(design[k]["latent_lag_diff"][i]) for k in LABELS)] for i,lag in enumerate(design["A"]["lag_grid"])))
    for kind,keys in METRICS.items():
        table(lines,f"{kind} Oracle 均值与跨重复标准差",["场景",*[NAMES[m] for m in keys]],
              ([k,*(f'{means[k][kind][m]["mean"]:.4f} ± {means[k][kind][m]["sd"]:.4f}' for m in keys)] for k in LABELS))
        table(lines,f"逐组 {kind} Oracle",["场景","种子号",*[NAMES[m] for m in keys]],
              ([k,r["rep"],*(fmt(r[kind][m]) for m in keys)] for k,g in rows.items() for r in g))
        confusion=("covariance_confusion",) if kind=="latent" else ("confusion","covariance_confusion","fixed_confusion")
        table(lines,f"{kind} Oracle 混淆矩阵",["场景","种子号",*("协方差组" if m=="covariance_confusion" else
                    "固定效应组" if m=="fixed_confusion" else "四类" for m in confusion)],
              ([k,i,*(matrix(vals) for vals in a)] for k,g in rows.items()
               for i,a in ([(r["rep"],[r[kind][m] for m in confusion]) for r in g]+
                           [("合计",[np.sum([r[kind][m] for r in g],axis=0).tolist() for m in confusion])])))
    table(lines,"配对变化与描述性 95% 区间",["场景对比","Oracle","指标","均差","95% 配对区间","正向 / 负向组数"],
          ([ab,k,NAMES[m],fmt(x["mean"])," ~ ".join(map(fmt,x["ci95"])),f'{x["positive"]}/{x["negative"]}']
           for ab,g in paired.items() for k,a in g.items() for m,x in a.items()))
    table(lines,"同一数据的秩 4 Oracle 减 Full Oracle",["场景","指标","均差","95% 配对区间"],
          ([s,NAMES[k],fmt(x["mean"])," ~ ".join(map(fmt,x["ci95"]))] for s,g in full_pca.items() for k,x in g.items()))
    table(lines,"增强对比与正交化的交互 (D−B−C+A)",["Oracle","指标","均差","95% 配对区间"],
          ([k,NAMES[m],fmt(a["mean"])," ~ ".join(map(fmt,a["ci95"]))] for k,g in interaction.items()
           for m,a in g.items() if m in ("ari","covariance_ari","covariance_accuracy")))
    table(lines,"数值稳定性",["场景","Oracle","通过","最终规则分布","最大平均概率差","最大个别概率差","最大 MAP 分歧","最坏每人 LL 差"],
          ([k,m,f'{v["passed"]}/{v["attempted"]}',", ".join(f'{q}: {n}' for q,n in v["budgets"].items()),
            *(f'{v[j]:.3g}' for j in ("max_mean_p_diff","max_p_diff","max_map_disagreement","max_ll_diff_per_subject"))]
           for k,g in numerics.items() for m,v in g.items()))
    table(lines,"逐组积分检查和耗时",["场景","种子号","Full Sobol power","Full 检查","PCA GH 阶数","PCA 检查","墙钟秒"],
          ([x["scenario"],x["rep"],x["precision"]["full"]["chosen_power"],x["precision"]["full"]["passed"],
            x["precision"]["pca"]["chosen_hermite"],x["precision"]["pca"]["passed"],f'{x["seconds"]:.1f}'] for x in flat))
    lines.extend(["", "潜在 Oracle 的 ARI、熵和 Brier 为二分类尺度。四类性能只在 Full 和 PCA 两个轨迹 Oracle 间比较。",
                  "完整日志记录各次积分的 Sobol scramble、ESS、似然、耗时及各类 MAP 分歧。五组样本的区间未作多重比较校正。",
                  "首次未通过的 Full 规则增加至 Sobol 2^15 或 2^16 点复核，判定阈值保持原样。原始预算、结果和复核结果分别存档，报告优先使用最高预算。",
                  "本阶段停在评审，未启动实际拟合。"])
    interpretation=ROOT/"interpretation.md"
    if interpretation.exists():
        lines+= ["",interpretation.read_text().strip()]
    (ROOT/"report.md").write_text("\n".join(lines)+"\n")
    print(f"{len(flat)} paired scenario records summarized.")


if __name__=="__main__":
    main()
