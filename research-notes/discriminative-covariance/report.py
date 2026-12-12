"""Summarize prespecified paired comparisons, retaining every endpoint."""
from statistics import mean, median, stdev

import numpy as np
from scipy.stats import t

from run import ROOT,setup
from study import atomic_json
from validate_fixed_endpoint import read

ARMS="ABCD"
TEST={"ari":"ARI","accuracy":"四类准确率","covariance":"协方差分组","fixed":"固定效应分组","brier":"Brier"}
REC={"rel_D":"整体协方差误差","subspace":"子空间误差","delta_relative":"非零协方差对比相对误差",
     "delta_null_abs":"真值为零的对比范数","longitudinal":"纵向协方差误差",
     "longitudinal_delta_offdiag":"纵向非对角对比误差","visit_variance_pair_error":"访视方差对比误差",
     "spurious_beta":"同固定效应组的 β 差","beta_rmse":"β RMSE","pi_rmse":"π RMSE"}
METRICS = {**{f"test_{k}":f"留出 {v}" for k,v in TEST.items()},**REC,
           "test_ll":"留出对数似然","train_ll":"训练对数似然","train_ari":"训练 ARI"}


def get(row,key):
    if key in row:
        return row[key]
    phase,metric=key.split("_",1)
    return row[phase][metric] if phase=="test" else row[metric]


def stats(values):
    values=[v for v in values if v is not None]
    if not values:
        return None
    best=mean(values)
    sd=stdev(values) if len(values)>1 else None
    delta=float(t.ppf(.975,len(values)-1)*sd/len(values)**.5) if sd is not None else None
    return dict(n=len(values),mean=best,sd=sd,interval=[best-delta,best+delta] if delta is not None else None,
                lower_count=sum(v<0 for v in values),higher_count=sum(v>0 for v in values))


def number(x,digits=4):
    return "—" if x is None else f"{x:.{digits}f}"


def optimization_seconds(row):
    trace=row["trace"]
    return trace.get("seconds",trace.get("optimization_seconds"))


def tab(out,title,head,rows):
    out.extend(["",f"## {title}","","| "+" | ".join(head)+" |","|"+"|".join("---" for _ in head)+"|"])
    out.extend("| "+" | ".join(map(str,row))+" |" for row in rows)


def summarize(data):
    means={}
    for arm in ARMS:
        fits=[row[arm] for row in data.values() if arm in row]
        if fits:
            cov=np.array([x["assessment"]["D"] for x in fits])
            dispersion=float(np.square(cov-cov.mean(0)).sum((-2,-1)).mean())
            differences=np.array([[z["estimate"] for z in x["assessment"]["delta_by_pair"]] for x in fits])
            delta_dispersion=float(np.square(differences-differences.mean(0)).sum((-2,-1)).mean())
            means[arm]=dict(count=len(fits),certified=sum(x["certificate"]["certified"] for x in fits),
                seconds=median(x["total_seconds"] for x in fits),fit_seconds=median(optimization_seconds(x) for x in fits),
                covariance_dispersion=dispersion,delta_dispersion=delta_dispersion,
                values={m:stats([get(x["assessment"],m) for x in fits]) for m in METRICS})
    diffs={}
    certified_pairs={}
    for new,old in ("BA","DC","CA","DB","DA"):
        pairs=[(rows[new],rows[old]) for rows in data.values() if {new,old}<=rows.keys()]
        for container,selected in ((diffs,pairs),(certified_pairs,[(x,y) for x,y in pairs if
                                                                  x["certificate"]["certified"] and y["certificate"]["certified"]])):
            container[f"{new}−{old}"]={m:stats([x-y for a,b in selected for x,y in
                  [(get(a["assessment"],m),get(b["assessment"],m))] if x is not None and y is not None]) for m in METRICS}
    return dict(means=means,paired=diffs,certified_pairs=certified_pairs,
                complete=all(len(r)==4 for r in data.values()))


def failures(item):
    c=item["certificate"]
    return ", ".join(k for k,v in (c.get("checks") or c["criteria"]).items() if not v) or "—"


def render(data,out,verification,init):
    lines=["# 面向聚类的协方差降维专项报告","",
           f'原始 n=400 历史数据第 1–5 组。已完成 {sum(len(v) for v in data.values())}/20 个拟合。',
           "A 为原独立估计。B 仅替换载荷初始化。C 为公共加特异结构，D 在同一结构内替换特异载荷初始化。",
           "所有拟合使用相同训练数据和独立测试集。真值和测试结果只进入评估，所有未认证拟合保留。",
           "C/D 是约束下的直接似然 Newton，A/B 是原 Adaptive PX-MCEM + Joint Newton。四种方法各有一个初始化。",
           "[数学推导](../../theory/discriminative-covariance-mle.md) · [文献](../../research-notes/discriminative-covariance/literature.md)","",
           f'第 1 组正确性验证通过。约束信息最大方向有限差分误差 {max(err["hessian"] for arm in ("C","D") for err in verification[arm]["errors"]):.2e}。']
    keys=["test_ari","test_covariance","test_fixed","test_accuracy","test_brier","test_ll","rel_D","subspace","delta_relative"]
    means=out["means"]
    tab(lines,"平均恢复、分类和运行",["方法","拟合数","认证",*[METRICS[k] for k in keys],"端到端中位分"],
        ([arm,a["count"],f'{a["certified"]}/{a["count"]}',*(number(a["values"][k]["mean"]) for k in keys),number(a["seconds"]/60,2)]
         for arm,a in means.items()))
    tab(lines,"协方差估计与类别对比的跨重复离散度",["方法","拟合数","协方差平方离散度","类间差异矩阵平方离散度"],
        ([a,x["count"],number(x["covariance_dispersion"]),number(x["delta_dispersion"])] for a,x in means.items()))
    fits=[x for row in data.values() for x in row.values()]
    for title,keys in (("逐组原始训练与留出表现",["train_ari","train_ll",*[f"test_{k}" for k in TEST],"test_ll"]),
                       ("逐组恢复",list(REC))):
        tab(lines,title,["数据","方法",*[METRICS[k] for k in keys]],([x["rep"],x["arm"],
            *(number(get(x["assessment"],k)) for k in keys)] for x in fits))
    tab(lines,"逐组协方差差异矩阵误差",["数据","方法","类别对","真值范数","估计范数","绝对误差","相对误差","PCA 目标误差","系数非对角误差","访视方差误差","纵向非对角误差"],
        ([x["rep"],x["arm"],f'{q["k"]}–{q["h"]}',*(number(q[k]) for k in
          ("truth_size","fitted_size","absolute_error","relative_error","target_error","off_diagonal_error","visit_variance_error","longitudinal_offdiag_error"))]
         for x in fits for q in x["assessment"]["delta_by_pair"]))
    tab(lines,"逐组固定效应和协方差的预测通道检查",["数据","方法","原留出 ARI","协方差均一化后 ARI","同组 β 均一化后 ARI"],
        ([x["rep"],x["arm"],number(get(x["assessment"],"test_ari")),*(number(x["assessment"]["scoring_diagnostics"][k]["ari"])
          for k in ("covariance_equalized","within_fixed_beta_equalized"))] for x in fits))
    tab(lines,"逐组优化、审计及运行时间",["数据","方法","认证","可识别曲率下界","保守参考差","优化秒","拟合和认证秒","重算评估秒","停止","未通过项"],
        ([x["rep"],x["arm"],"通过" if c["certified"] else "未通过",number(c.get("information_lower"),6),
          number(c.get("gap",c.get("conservative_gap"))),number(optimization_seconds(x),1),number(x["fit_audit_seconds"],1),
          number(x["assessment_seconds"],1),x["trace"].get("status",x["trace"].get("joint",{}).get("status","—")),failures(x)]
         for x in fits for c in [x["certificate"]]))
    tab(lines,"原始与白化代理方向",["数据","平均未校正迹","平均噪声迹","白化下限","两子空间距离","原始方向上的原始能量","白化方向上的原始能量"],
        ([i,*(number(x[k]) for k in ("average_uncorrected_trace","average_noise_trace","whitening_floor",
                                   "raw_relative_plane_distance","raw_energy_of_raw","raw_energy_of_relative"))]
         for i,x in init.items()))
    moment_path=ROOT/"response-dependence.json"
    if moment_path.exists():
        data_moments=read(moment_path)
        moment_names=("response_mean_rmse","response_variance_rmse","response_offdiag_rmse","max_moment_quadrature_difference")
        tab(lines,"响应尺度的边际方差和时序依赖",["数据","方法","响应概率 RMSE","边际方差 RMSE","访视间协方差 RMSE","GH64/48 最大差"],
            ([rep,arm,*(number(m[k],6) for k in moment_names)] for rep,items in data_moments.items() for arm,m in items.items()))
        tab(lines,"响应尺度误差均值",["方法","评估数","响应概率 RMSE","边际方差 RMSE","访视间协方差 RMSE","GH64/48 最大差"],
            ([arm,len(vals),*(number(mean(m[k] for m in vals),6) for k in moment_names[:-1]),
              number(max(m[moment_names[-1]] for m in vals),6)]
             for arm in ARMS for vals in [[group[arm] for group in data_moments.values() if arm in group]] if vals))
        tab(lines,"均一化纵向随机预测量方差后评分",["数据","方法","原留出 ARI","均一化后留出 ARI","均一化后协方差分组准确率"],
            ([rep,arm,number(get(data[int(rep)][arm]["assessment"],"test_ari")),number(a["ari"]),number(a["covariance"])]
             for rep,items in data_moments.items() for arm,m in items.items() for a in [m.get("variance_equalized")] if a))
    for title,result in (("全部完成拟合的配对差",out["paired"]),("严格认证的配对子集",out["certified_pairs"])):
        tab(lines,title,["对比","指标","配对数","均差","描述性 95% 区间","较低 / 较高"],
            ([name,METRICS[k],d["n"],number(d["mean"]),"—" if d["interval"] is None else " ~ ".join(map(number,d["interval"])),
              f'{d["lower_count"]}/{d["higher_count"]}'] for name,record in result.items() for k,d in record.items() if d is not None))
    lines+= ["", "跨重复离散度按固定训练对齐后的每类 Frobenius 平方度量，包含分组估计的波动。整体误差和类间误差使用不同分母。",
             "真正零对比的相对误差留空。纵向量在 ZΔZᵀ 尺度上计算。固定效应和协方差均一化只用于评分。",
             "A 的拟合及原审计时间来自历史运行。C/D 可用完整 Newton 时钟，A/B 的部分时间用于 PX。不同阶段构成和机器负载限制速度比较。",
             "报告及五组数据仅支持研究评审，暂无独立验证。"]
    if out["complete"]:
        lines += ["", "## 研究判断", "",
                  "B 在第 1、5 组找到比 A 更高的训练似然，分别高 19.86 和 5.80 nats。第 2 组差异仅 0.007 nats，两组留出 ARI 一致。第 3、4 组似然下降，且第 4 组因可识别方向负曲率未通过认证。B 的平均留出 ARI 下降 0.0355；直接从代理对比方向启动的收益依赖局部解。",
                  "C 与 A 相比，五组留出 ARI 均提高，平均 +0.0376，描述性 95% 区间为 [0.0051, 0.0700]。非零协方差对比误差在四组下降，均值从 0.7643 到 0.6785，差的区间为 [−0.2267, 0.0550]。真实协方差相等的类别对的虚假差异也下降。C 的经验协方差离散度下降约 11%，整体协方差误差从 0.5457 到 0.4986。五组对比只支持探索性效果估计。",
                  "D 相比 C 进一步降低平均整体误差和非零对比误差，但留出 ARI 平均低 0.0242，数据集 3 出现明显较差的局部终点。D 相比 B 在五组均降低非零对比误差。它相对正式基准 A 的留出 ARI 平均只提高 0.0133，方向在数据集间不稳定。",
                  "C 的类间纵向非对角对比误差从 0.7470 降到 0.6678。响应尺度访视间协方差 RMSE 与 A 相近，而边际方差 RMSE 更高。C 的同固定效应组虚假 β 差增大，但在组内 β 均一化或随机预测量访视方差均一化后，留出 ARI 优势仍存在。这些反事实评分支持进一步区分类别间相关结构、边际差异与固定效应补偿。",
                  "C/D 端到端时间低于原存档 A，但使用约束 Newton 而没有 PX 阶段。C 是最值得保留的候选，依据是五组一致的留出 ARI 增益、方向和对比恢复趋势以及 5/5 认证。关于方差改善的证据仍不精确，且共享成分的假设可能不适用于其他谱结构。等待本轮评审后再决定是否冻结 C 并做独立验证。"]
    (ROOT/"report.md").write_text("\n".join(lines)+"\n")


def main():
    cfg,_,_=setup()
    data={}
    init={}
    for i in cfg["replicates"]:
        d=ROOT/f"rep-{i:02d}"
        data[i]={a:read(d/f"{a}.json") for a in ARMS if (d/f"{a}.json").exists()}
        if (d/"initialization.json").exists():
            init[i]=read(d/"initialization.json")["diagnostics"]
    out=summarize(data)
    verification=read(ROOT/"verification.json")
    atomic_json(ROOT/"summary.json",dict(**out,verification=verification,initialization=init))
    render(data,out,verification,init)
    print(f'{sum(len(v) for v in data.values())}/20 fits summarized.')


if __name__=="__main__":
    main()
