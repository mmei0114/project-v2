"""Render a paired analysis without dropping uncertified fits."""
from importlib.util import module_from_spec, spec_from_file_location
import hashlib
from statistics import mean, median
import numpy as np

from run import DIR, ROOT, METHODS, data_hashes, inputs, paired_data, read, settings
from study import atomic_json

spec=spec_from_file_location("dense_easy_report_helpers",DIR.parent/"easy-mle-pilot"/"report.py")
helper=module_from_spec(spec)
# Only its rendering/statistics helpers are used, and its imports resolve to this pilot.
spec.loader.exec_module(helper)
stat,fmt,interval,tbl,mat=helper.stat,helper.fmt,helper.interval,helper.tbl,helper.mat
LABELS={"mle":"Independent PCA-MLE","full":"Full Oracle","pca":"PCA Oracle","rank6":"Rank-6 Oracle","rank8":"Rank-8 Oracle"}
METRICS=helper.METRICS|{"covariance_ari":"协方差组 ARI"}
PARAMETERS=helper.PARAMETERS|{"offdiag_relative":"非对角恢复相对误差"}


def collect():
    _,pilot,_,_=settings()
    truth,_,_=inputs()
    rows=[]
    for rep in pilot["replicates"]:
        folder=ROOT/f"rep-{rep:02d}"
        fit,oracle=map(read,(folder/"fit.json",folder/"oracle.json"))
        probe=read(folder/"rank-probe.json") if (folder/"rank-probe.json").exists() else None
        if fit["meta"]!=oracle["meta"] or (probe is not None and fit["meta"]!=probe["meta"]):
            raise ValueError(f"Mismatched datasets in replicate {rep}.")
        hashes=oracle.get("data_hashes") or data_hashes(*paired_data(oracle["meta"],pilot,truth))
        with np.load(folder/"mle-posterior.npz") as a:
            if any(hashlib.sha256(np.ascontiguousarray(a[k]).tobytes()).hexdigest()!=v for k,v in hashes.items()):
                raise ValueError(f"MLE dataset differs from Oracle replay in replicate {rep}.")
        fit["assessment"]={s:fit["assessment"][s]|oracle["assessment"][s]|
                           (probe["assessment"][s] if probe is not None else {}) for s in ("train","test")}
        fit.update(oracle=oracle,probe=probe)
        rows.append(fit)
    if len({r["meta"]["data_seed"] for r in rows})!=5 or len({r["meta"]["test_seed"] for r in rows})!=5:
        raise ValueError("Replicate seeds are not unique.")
    return rows,pilot


def main():
    rows,_=collect()
    design=read(ROOT/"design.json")
    decision=read(ROOT/"rank-decision.json")
    estimates=[*METHODS,*(("rank6","rank8") if decision["triggered"] else ())]
    result={phase:{method:{m:stat([r["assessment"][phase][method][m] for r in rows]) for m in METRICS} for method in estimates}
            for phase in ("train","test")}
    comparisons=[("full","pca"),("pca","mle"),("full","mle")]
    if decision["triggered"]:
        comparisons += [("rank6","pca"),("rank8","pca"),("full","rank6"),("full","rank8")]
    gaps={s:{f"{a}-{b}":{m:stat([r["assessment"][s][a][m]-r["assessment"][s][b][m] for r in rows]) for m in METRICS}
             for a,b in comparisons} for s in result}
    params={k:stat([r["parameters"][k] for r in rows]) for k in PARAMETERS}
    angles=[r["parameters"]["pooled_group_angles"] for r in rows]
    diagnostics=[helper.certificate(r) for r in rows]
    precision={phase:{m:[(r["probe"] if m.startswith("rank") else r["oracle"])["precision"][phase][m] for r in rows]
                       for m in estimates if m!="mle"} for phase in result}
    failure_counts={m:{k:sum(not x["passed"] for x in v) for k,v in a.items()} for m,a in precision.items()}
    heldout_conf={m:np.sum([r["assessment"]["test"][m]["confusion"] for r in rows],axis=0).tolist() for m in estimates}
    cross_dataset={m:{k:stat([r["assessment"]["test"][m][k]-r["assessment"]["train"][m][k] for r in rows])
                      for k in ("ari","log_per_subject")} for m in estimates}
    atomic_json(ROOT/"summary.json",dict(results=result,gaps=gaps,parameters=params,
         certification=diagnostics,oracle_failures=failure_counts,rank_decision=decision,
         holdout_confusion=heldout_conf,test_minus_train=cross_dataset,group_angles=angles,
         signed_offdiag_correlation=stat([mean(r["parameters"]["offdiag_corr"]) for r in rows]),
         fit_wall_median_seconds=median(x["wall_seconds"] for x in diagnostics)))
    lines=["# 稠密协方差 Independent PCA-MLE pilot","",
           "附件矩阵保持原精度。其余使用冻结 Easy 的 X/Z、固定效应、权重、组结构及五套种子。训练每组 400 人，独立留出每组 120 人。数据间配对共享标签、标准正态基础抽样和 Bernoulli 随机数。",
           "代表性热图固定取第 1 组。正式初始化、Adaptive PX-MCEM、Newton、数值认证和 MAP 规则保持冻结，未认证估计纳入分析。",
           "[方法与诊断定义](../../theory/dense-covariance-pilot.md) · [配置](../../research-notes/dense-covariance-pilot/config.json) · [计算日志](run.log)"]
    tbl(lines,"输入矩阵和设计检查",["组","迹","最小特征值","PCA 方差比例","λ4−λ5","坐标方差","全部特征值降序"],
        ([g,fmt(design["trace"][i],10),fmt(design["min_eigenvalues"][i]),fmt(design["rank4_fraction"][i]),
          fmt(design["rank4_gap"][i]),", ".join(fmt(x,9) for x in design["coordinate_variances"][i]),
          ", ".join(map(fmt,design["eigenvalues"][i]))] for i,g in enumerate(("A","B"))))
    lines+=["",f'Fourier 坐标顺序为 {", ".join(design["coordinates"])}。',
            f'原始矩阵谱不完全相同，最大特征值差 {fmt(design["spectrum_max_difference"])}。在原始访视网格上，满秩模型两组的最大单访视概率差为 {design["marginal_ab_max"]:.2e}。秩 4 Oracle 的对应差为 {design["pca_marginal_ab_max"]:.4f}。']
    tbl(lines,"训练与独立留出均值",["集合","方法",*METRICS.values()],
        ([s,LABELS[m],*(fmt(result[s][m][k]["mean"]) for k in METRICS)] for s in result for m in estimates))
    tbl(lines,"每组训练与独立留出得分",["组","集合","方法",*METRICS.values()],
        ([r["rep"],s,LABELS[m],*(fmt(r["assessment"][s][m][k]) for k in METRICS)]
         for r in rows for s in result for m in estimates))
    tbl(lines,"逐组混淆矩阵",["组","集合","方法","四类","固定效应组","协方差组"],
        ([r["rep"],s,LABELS[m],*(mat(r["assessment"][s][m][k]) for k in ("confusion","fixed_confusion","covariance_confusion"))]
         for r in rows for s in result for m in estimates))
    tbl(lines,"Oracle 与实际估计的配对差",["集合","比较","指标","配对均差","描述性 95% 区间"],
        ([s,g,METRICS[m],fmt(v["mean"]),interval(v)] for s,a in gaps.items() for g,b in a.items() for m,v in b.items()))
    tbl(lines,"逐组 ARI 分解",["组","集合","Full−PCA","PCA−MLE","Full−MLE"],
        ([r["rep"],s,*(fmt(r["assessment"][s][a]["ari"]-r["assessment"][s][b]["ari"]) for a,b in comparisons[:3])]
         for r in rows for s in result))
    tbl(lines,"逐组与平均参数恢复",["组",*PARAMETERS.values()],
        [*[([r["rep"],*(fmt(r["parameters"][k]) for k in PARAMETERS)]) for r in rows],
         ["均值",*(fmt(v["mean"]) for v in params.values())],["95% 区间",*(interval(v) for v in params.values())]])
    tbl(lines,"类别间协方差对比与方向",["组","类别对","真差范数","估计差范数","绝对误差","相对误差"],
        ([r["rep"],"/".join(map(str,v["classes"])),*(fmt(v[k]) for k in ("truth_norm","estimated_norm","absolute_error","relative_error"))]
         for r in rows for v in r["parameters"]["covariance_contrasts"]))
    tbl(lines,"有符号非对角恢复与两组方向",["组","各类别非对角相关","估计两组前四维主角"],
        ([r["rep"],", ".join(map(fmt,r["parameters"]["offdiag_corr"])),", ".join(fmt(x,1) for x in r["parameters"]["pooled_group_angles"])] for r in rows))
    tbl(lines,"生产终点认证",["组","通过","可识别得分","信息下界","终点 GH / Sobol 差","参照差 nats","PX 协方差位移",
                            "PX M 步残差","固定 Q R-hat / ESS / MCSE","失败项"],
        ([d["rep"],d["certified"],fmt(d["score"],7),fmt(d["info_lower"],6)," / ".join(map(fmt,d["independent"])),
          fmt(d["reference_gap"]),fmt(d["px_movement"]["covariance"],6),fmt(d["px_mstep_score"],8),
          " / ".join(fmt(d["q_diag"][k],6) for k in ("rhat","ess","mcse")),", ".join(d["failed"]) or "—"] for d in diagnostics))
    tbl(lines,"计算时间与停止",["组","PX 秒","Newton 秒","固定审计秒","MLE 总秒","MLE 峰值 GiB","Full/PCA Oracle 秒",
                               "高秩 Oracle 秒","Newton 停止"],
        ([d["rep"],fmt(d["px_seconds"],1),fmt(d["newton_seconds"],1),fmt(d["phases"].get("fixed_endpoint_audit"),1),
          fmt(d["wall_seconds"],1),fmt(d["peak_gib"],2),fmt(r["oracle"]["wall_seconds"],1),
          fmt(r["probe"]["wall_seconds"],1) if r["probe"] else "—",d["newton_stop"]] for r,d in zip(rows,diagnostics)))
    tbl(lines,"逐组 Oracle 数值稳定性",["集合","方法","组","通过","最终预算","后验平均差上限","最大 MAP 差","最坏每人似然差"],
        ([s,LABELS[m],i,v["passed"],v.get("chosen_power",v.get("chosen_hermite")),
          *(f'{max(x[k] for x in v["history"][-1]["checks"].values()):.4g}' for k in
            ("mean_abs_probability_difference","map_disagreement","absolute_ll_difference_per_subject"))]
         for s,d in precision.items() for m,rs in d.items() for i,v in enumerate(rs,1)))
    lines+=["","描述性区间以五个数据集为单位，未校正多重比较。实际 MLE 的留出对数似然使用冻结终点规则的 Hermite 阶数。Oracle 采用单独积分审计。",
             "热图使用统一的有符号颜色尺度。纵向协方差以全矩阵表示，可保留同一滞后下的位置变化。"]
    conclusion=ROOT/"conclusions.md"
    if conclusion.exists():
        lines+=["",conclusion.read_text().strip()]
    for name,title in (("covariance","真实、截断和拟合协方差"),("eigenvalues","真实与拟合特征值"),
                       ("longitudinal","潜在线性预测量的时间协方差"),("confusion","训练与留出混淆矩阵")):
        if (ROOT/f"figures/{name}.png").exists():
            lines+=["",f"![{title}](figures/{name}.png)"]
    (ROOT/"report.md").write_text("\n".join(lines)+"\n")
    print(f"Reported all {len(rows)} runs, {sum(x['certified'] for x in diagnostics)} certified, rank probe={decision['triggered']}.",flush=True)


if __name__=="__main__":
    main()
