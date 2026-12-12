"""Prespecified pilot summaries and paired uncertainty at the dataset level."""
from collections import Counter
from statistics import mean,median,stdev

import numpy as np
from scipy.stats import t

from run import METHODS,ROOT,settings
from study import atomic_json
from validate_fixed_endpoint import read

LABELS={"mle":"Independent PCA-MLE","full":"Full Oracle","pca":"PCA Oracle"}
METRICS={"ari":"ARI","accuracy":"四类准确率","fixed":"固定效应分组准确率","covariance":"协方差分组准确率",
         "brier":"Brier","entropy":"后验熵","log_likelihood":"总对数似然","log_per_subject":"每人对数似然"}
PARAMETERS={"beta_rmse":"β RMSE","pi_rmse":"π RMSE","full_relative":"相对满秩协方差误差",
            "pca_relative":"相对 PCA 目标误差","projection":"主投影误差","eigenvalue_rmse":"前四特征值 RMSE",
            "nonzero_contrast_error":"异组协方差对比相对误差","null_contrast_norm":"同组虚假对比范数",
            "offdiag_relative":"虚假非对角协方差相对范数","longitudinal_relative":"纵向相对误差",
            "longitudinal_offdiag_relative":"纵向非对角相对误差","lag_mean_rmse":"滞后平均协方差 RMSE"}
LONG_PARAMETER_KEYS=["longitudinal_relative","longitudinal_offdiag_relative","lag_mean_rmse"]


def stat(values):
    a=[x for x in values if x is not None]
    if not a:
        return dict(n=0,mean=None,sd=None,ci95=None)
    mu=mean(a)
    if len(a)==1:
        return dict(n=1,mean=mu,sd=None,ci95=None)
    sd=stdev(a)
    radius=float(t.ppf(.975,len(a)-1)*sd/np.sqrt(len(a)))
    return dict(n=len(a),mean=mu,sd=sd,ci95=[mu-radius,mu+radius],
                below=sum(x<0 for x in a),above=sum(x>0 for x in a))


def fmt(x, digits=4):
    return "—" if x is None else f"{x:.{digits}f}"


def interval(a):
    return "—" if a["ci95"] is None else " ~ ".join(map(fmt,a["ci95"]))


def mat(m):
    return " / ".join(", ".join(map(str,x)) for x in m)


def tbl(lines,title,headers,rows):
    lines+=["",f"## {title}","","| "+" | ".join(headers)+" |","|"+"|".join("---" for _ in headers)+"|"]
    lines.extend("| "+" | ".join(map(str,r))+" |" for r in rows)


def certificate(item):
    f=item["deterministic"]
    a=item["likelihood"]
    reference=item["reference"]
    info=item["information"]
    diag=item["chains"]["full"][-1]["q"]
    def integration(integral):
        hi=integral["hermite"][-1]["ll"]
        return [abs(hi-integral["hermite"][-2]["ll"]),
                max(abs(z["ll"]-hi) for z in integral["rqmc"][-2:])]
    move={k:max(x["step"][k] for x in f["maps"]) for k in ("beta","pi","covariance")}
    qchain=item["chains"]["subject"][-1]
    diagnostics=list(qchain["rows"].values())
    return dict(rep=item["rep"],certified=item["certificate"]["certified"],
                 failed=[k for k,v in item["certificate"]["criteria"].items() if not v],
                 score=item["certificate"]["invariant_score"],horizontal=item["certificate"]["observed_score"],
                 info_lower=info["lower"],info_eig=info["orders"][-1]["eigen_min"],info_diff=info["quadrature_difference"],
                 independent=integration(a),reference_independent=integration(reference),
                 px_movement=move,px_mstep_score=max(x["residual"] for x in f["maps"]),
                 px_gain_bound=f["likelihood"]["upper"],px_paired_precise=f["likelihood"]["reliable"],
                 px_max_order_difference=max(f["difference"][k] for k in move),
                 q_diag={k:diag[k] for k in ("rhat","ess","mcse")},
                 subject_rhat=max((s["rhat"] for s in diagnostics if s["rhat"] is not None),default=None),
                 subject_ess=min((s["ess"] for s in diagnostics if s["ess"] is not None),default=None),
                 subject_passed=qchain["passed"],reference_gap=item["certificate"]["conservative_gap"],
                 px_stop=item["run"]["starting"]["status"],newton_stop=item["run"]["joint"]["status"],
                 px_seconds=item["run"]["starting"]["time"],newton_seconds=item["run"]["joint"]["time"],
                 phases={p["name"]:p["wall_seconds"] for p in item["profile"]["phases"]},
                 peak_gib=item["profile"]["peak_rss_bytes"]/1024**3,
                 wall_seconds=item["profile"]["wall_seconds"])


def collect():
    pilot,_,_=settings()
    rows=[]
    for r in pilot["replicates"]:
        path=ROOT/f"rep-{r:02d}"/"result.json"
        if not path.is_file():
            continue
        item=read(path)
        if item["status"]!="complete":
            raise ValueError(f"Incomplete fit at {path}.")
        rows.append(item)
    return pilot,rows


def main():
    pilot,rows=collect()
    if not rows:
        raise SystemExit("No results to summarize.")
    avg={s:{k:{m:stat([r["assessment"][s][k][m] for r in rows]) for m in METRICS} for k in METHODS}
         for s in ("train","test")}
    gaps={s:{k:{m:stat([r["assessment"][s][k][m]-r["assessment"][s]["mle"][m] for r in rows]) for m in METRICS}
             for k in ("full","pca")} for s in ("train","test")}
    gen={k:{m:stat([r["assessment"]["test"][k][m]-r["assessment"]["train"][k][m] for r in rows])
            for m in METRICS if m!="log_likelihood"} for k in METHODS}
    params={k:stat([r["parameters"][k] for r in rows]) for k in PARAMETERS}
    audits=[certificate(x) for x in rows]
    paired_rows=[r for r in rows if r["certificate"]["certified"]]
    certified_sensitivity=stat([r["assessment"]["test"]["pca"]["ari"]-r["assessment"]["test"]["mle"]["ari"] for r in paired_rows])
    bad=Counter(k for x in audits for k in x["failed"])
    num={key:sum(r["heldout_oracle_precision"][key]["passed"] for r in rows) for key in ("full","pca")}
    atomic_json(ROOT/"summary.json",dict(complete=len(rows)==5,finished=len(rows),
                means=avg,oracle_minus_mle=gaps,test_minus_train=gen,parameters=params,
                certification=audits,failures=dict(bad),heldout_oracle_precision=num,
                certified_only_test_pca_ari_gap=certified_sensitivity))
    lines=["# Easy 场景 Independent PCA-MLE 试验","",
           f'本报告包含锁定队列的 {len(rows)}/5 个拟合。训练响应和真实标签逐元素复现 F × 1.5 的原校准存档。独立测试集每组 120 人，种子事先固定。',
           "运行冻结的 Adaptive PX-MCEM、Joint Newton 和完整固定终点认证。所有生成估计的终点均进入主分析。训练端标签只用于评估的匈牙利对齐，测试集沿用该置换。",
           "[构造与指标说明](../../theory/easy-mle-pilot.md) · [锁定配置](../../research-notes/easy-mle-pilot/config.json) · [计算日志](run.log)"]
    tbl(lines,"训练与测试均值",["集合","方法",*METRICS.values()],
        ([s,LABELS[k],*(fmt(avg[s][k][m]["mean"]) for m in METRICS)] for s in avg for k in METHODS))
    tbl(lines,"每组训练和测试得分",["组","集合","方法",*METRICS.values()],
        ([r["rep"],s,LABELS[k],*(fmt(r["assessment"][s][k][m]) for m in METRICS)]
         for r in rows for s in avg for k in METHODS))
    tbl(lines,"混淆矩阵",["组","集合","方法","四类","固定效应组","协方差组"],
        ([r,s,LABELS[k],*[mat(m[c]) for c in ("confusion","fixed_confusion","covariance_confusion")]]
         for s in avg for k in METHODS for r,m in
           ([(x["rep"],x["assessment"][s][k]) for x in rows]+
            [("合计",{c:np.sum([x["assessment"][s][k][c] for x in rows],axis=0) for c in
                                     ("confusion","fixed_confusion","covariance_confusion")})])))
    tbl(lines,"Oracle 减 MLE 的配对差",["集合","Oracle","组号","指标","差值"],
        ([s,LABELS[k],r["rep"],METRICS[m],fmt(r["assessment"][s][k][m]-r["assessment"][s]["mle"][m])]
         for s in avg for k in ("full","pca") for r in rows for m in METRICS))
    tbl(lines,"配对差均值与描述性 95% 区间",["集合","Oracle","指标","均差","区间"],
        ([s,LABELS[k],METRICS[m],fmt(x["mean"]),interval(x)] for s,a in gaps.items()
         for k,items in a.items() for m,x in items.items()))
    tbl(lines,"同方法测试减训练的配对变化",["方法","指标","均差","区间"],
        ([LABELS[k],METRICS[m],fmt(x["mean"]),interval(x)] for k,g in gen.items() for m,x in g.items()))
    keys=[k for k in PARAMETERS if k not in LONG_PARAMETER_KEYS]
    for group,title in ((keys,"参数恢复"),(LONG_PARAMETER_KEYS,"纵向恢复")):
        tbl(lines,title,["组",*[PARAMETERS[k] for k in group]],
            ([r["rep"],*(fmt(r["parameters"][k]) for k in group)] for r in rows))
    tbl(lines,"跨重复参数恢复均值",["指标","均值","描述性 95% 区间"],
        ([PARAMETERS[k],fmt(x["mean"]),interval(x)] for k,x in params.items()))
    tbl(lines,"类别间协方差结构",["组","类别对","真差范数","估计差范数","绝对误差","相对误差"],
        ([r["rep"],f'{z["classes"][0]}–{z["classes"][1]}',*(fmt(z[k]) for k in
          ("truth_norm","estimated_norm","absolute_error","relative_error"))] for r in rows for z in r["parameters"]["covariance_contrasts"]))
    tbl(lines,"子空间与特征值逐类检查",["组","类别","主角（°）","前四特征值","相对满秩误差","主投影误差"],
        ([r["rep"],k+1,", ".join(fmt(x,1) for x in v["angles"]) if v["angles"] is not None else "—",
          ", ".join(map(fmt,r["parameters"]["eigenvalues"][k])),fmt(v["rel_D"]),fmt(v["subspace"])]
         for r in rows for k,v in enumerate(r["parameters"]["covariance_by_class"])))
    tbl(lines,"两个协方差组的区分",["组","两平均协方差空间的主角 (°)","1/3 的投影距离","2/4 的投影距离"],
        ([r["rep"],", ".join(fmt(x,2) for x in r["parameters"]["pooled_group_angles"]),
          *[fmt(x) for x in r["parameters"]["within_group_projection_distances"]]] for r in rows))
    tbl(lines,"终点认证",["组","通过","可识别得分","水平得分","观测信息下界","独立似然 GH / RQMC 差",
                         "参照 GH / RQMC 差","局部参照差 nats","PX β / π / 协方差位移","PX M 步残差","PX 似然增益上界","失败项"],
        ([a["rep"],a["certified"],fmt(a["score"],7),fmt(a["horizontal"],7),fmt(a["info_lower"],6),
          " / ".join(map(fmt,a["independent"]))," / ".join(map(fmt,a["reference_independent"])),fmt(a["reference_gap"]),
          " / ".join(fmt(x,6) for x in a["px_movement"].values()),fmt(a["px_mstep_score"],8),fmt(a["px_gain_bound"],5),
          ", ".join(a["failed"]) or "—"] for a in audits))
    tbl(lines,"末端 MCMC、计算耗时及峰值内存",["组","固定 Q R-hat","固定 Q ESS","固定 Q MCSE","抽查 R-hat 最大","抽查 ESS 最小",
           "PX 秒","Newton 秒","认证秒","MLE 评估秒","测试 Oracle 秒","合计秒","峰值 RSS GiB","PX 停止","Newton 停止"],
        ([a["rep"],fmt(a["q_diag"]["rhat"]),fmt(a["q_diag"]["ess"],0),fmt(a["q_diag"]["mcse"],6),
          fmt(a["subject_rhat"]),fmt(a["subject_ess"],0),fmt(a["px_seconds"],1),fmt(a["newton_seconds"],1),
          fmt(a["phases"].get("fixed_endpoint_audit"),1),fmt(a["phases"].get("mle_assessment"),1),
          fmt(sum(a["phases"].get(k,0) for k in ("test_full_oracle","test_pca_oracle")),1),
          fmt(a["wall_seconds"],1),fmt(a["peak_gib"],2),a["px_stop"],a["newton_stop"]] for a in audits))
    tbl(lines,"留出 Oracle 的数值检查",["组","方法","通过","最终阶数或次幂","最大 MAP 差","最坏每人似然差","计算秒"],
        ([r["rep"],LABELS[k],v["passed"],v.get("chosen_power",v.get("chosen_hermite")),
          fmt(max(x["map_disagreement"] for x in v["history"][-1]["checks"].values())),
          fmt(max(x["absolute_ll_difference_per_subject"] for x in v["history"][-1]["checks"].values()),6),
          fmt(next((p["wall_seconds"] for p in r["profile"]["phases"] if p["name"]==f"test_{k}_oracle"),None),1)]
         for r in rows for k,v in r["heldout_oracle_precision"].items()))
    lines+=["","所有区间以数据集为单位，使用五组配对 t 区间，未作多重比较调整。混淆矩阵的行是真值，列是 MAP 决策。",
             "第 1 组在拟合前指定为代表性热图。统计误差使用训练对齐的估计。相对 PCA 误差的分母是 PCA 目标自身的范数，同时归档与历史一致的满秩分母版本。",
             "纵向函数绘图使用同一滞后的所有访视对均值。完整纵向矩阵误差另列。固定效应轨迹图使用无随机效应的线性预测量。",
             "MLE 的积分阶数沿用正式终点规则；Oracle 的积分精度独立审核。任何未通过标记均保留。"]
    interpretation=ROOT/"interpretation.md"
    if interpretation.is_file():
        lines+=["",interpretation.read_text().strip()]
    for f,caption in (
        ("ari","训练与留出的逐组 ARI"),
        ("confusion","训练与留出四分类混淆矩阵"),
        ("covariance-rep01","代表组协方差与真值"),
        ("covariance-pooled","五组平均矩阵与标准差"),
        ("eigenvalues","特征值谱"),
        ("harmonics","谐波对平均方差"),
        ("longitudinal","滞后平均纵向协方差函数"),
        ("fixed-trajectories","固定效应线性预测轨迹"),
        ("optimization","五组优化轨迹")):
        if (ROOT/f"figures/{f}.png").is_file():
            lines+=["",f'![{caption}](figures/{f}.png)']
    (ROOT/"report.md").write_text("\n".join(lines)+"\n")
    print(f'{len(rows)}/5 fits. Certificate: {sum(a["certified"] for a in audits)}/{len(rows)}. Held-out Oracle checks: {num}.',flush=True)


if __name__=="__main__":
    main()
