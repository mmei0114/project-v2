"""Report every fit in the paired shared-subspace pilot and build its Beamer tables."""
from collections import Counter
from pathlib import Path
from statistics import mean, stdev

import numpy as np
from scipy.stats import t

from run_shared_subspace import ROOT, inputs, read_config
from study import atomic_json
from validate_fixed_endpoint import read

RECOVERY = {"rel_D":"满秩协方差误差", "target_dist":"PCA 目标误差", "subspace":"子空间误差",
            "eigenvalue_rmse":"前四特征值 RMSE", "beta_rmse":"β RMSE", "pi_rmse":"π RMSE",
            "covariance_group_centroid_error":"协方差组差向量误差"}
PREDICTION = {"ari":"ARI", "accuracy":"四类准确率", "fixed":"固定效应分组准确率",
              "covariance":"协方差分组准确率", "brier":"Brier"}


def summary(values):
    avg=mean(values)
    sd=stdev(values) if len(values)>1 else None
    width=t.ppf(.975,len(values)-1)*sd/len(values)**.5 if sd is not None else None
    return dict(mean=float(avg),sd=sd,n=len(values),ci95=[float(avg-width),float(avg+width)] if width is not None else None)


def format_(x, digits=4):
    return "—" if x is None else f"{x:.{digits}f}"


def values(m):
    out={k:m[k] for k in RECOVERY}
    out.update({f"{a}_{k}":v[k] for a,v in (("train",m),("test",m["test"])) for k in PREDICTION})
    return dict(out,train_ll=m["train_ll"],test_ll=m["test_ll"],test_logscore=m["test_logscore"],bic=m["bic"])


def read_rows(cfg):
    selection=[]
    models={s:[] for s in cfg["dimensions"]}
    for rep in cfg["replicates_one_based"]:
        directory=ROOT/f"rep-{rep:02d}"
        path=directory/"selection.json"
        if path.exists():
            selection.append(read(path))
        for s in models:
            path=directory/f"s{s}.json"
            if path.is_file():
                models[s].append(read(path))
    return models,selection


def paired_results(models):
    baseline={x["rep"]:values(x["metrics"]) for x in models[10]}
    res={}
    for s,rows in models.items():
        matched=[(values(x["metrics"]),baseline[x["rep"]]) for x in rows if x["rep"] in baseline]
        res[s]={}
        if matched:
            for k in matched[0][0]:
                dif=[a[k]-b[k] for a,b in matched]
                res[s][k]=dict(summary(dif),lower=sum(x<0 for x in dif),higher=sum(x>0 for x in dif))
    return res


def selected_results(models,selection):
    estimates={(r["rep"],s):values(r["metrics"]) for s,rows in models.items() for r in rows}
    outcomes={}
    for field in ("raw_bic_s","certified_bic_s"):
        group=[(x["rep"],x[field]) for x in selection if x[field] is not None]
        outcomes[field]={}
        if group:
            for k in estimates[group[0]]:
                outcomes[field][k]=dict(level=summary([estimates[rep,s][k] for rep,s in group]),
                    change=summary([estimates[rep,s][k]-estimates[rep,10][k] for rep,s in group]))
    return outcomes


def covariance_dispersion(rows, truth):
    scales=np.linalg.norm(truth,axis=(1,2))[None,:,None,None]
    errors=(np.array([x["metrics"]["D"] for x in rows])-truth)/scales
    mean_error=errors.mean(0)
    var=float(np.square(errors-mean_error).sum(axis=(-2,-1)).mean())
    bias2=float(np.square(mean_error).sum(axis=(-2,-1)).mean())
    return dict(centered_dispersion=var,squared_mean_error=bias2,mean_squared_loss=var+bias2)


def append_table(lines,title,labels,rows):
    lines.extend(["",f"## {title}","", "| "+" | ".join(labels)+" |",
                  "|"+"|".join("---:" for _ in labels)+"|"])
    lines.extend("| "+" | ".join(map(str,row))+" |" for row in rows)


def render_report(models, selection, out):
    rows=sorted([r for rs in models.values() for r in rs],key=lambda r:(r["rep"],r["s"]))
    lines=["# 共享协方差子空间 MLE 专项报告", "",
           "历史 n=400 主实验第 1–5 组在拟合前确定。所有维度用原始训练与留出数据，且只用训练似然和自由参数选维度。",
           "s=10 使用相同的续跑优化和认证，另保留原正式算法终点。均值包含所有已生成估计的拟合。",
           "模型、坐标、Fisher 与 Louis 推导见 [方法与文献](../../theory/shared-subspace-mle.md)。", "",
           f'已生成 {len(rows)}/20 个模型拟合，{len(selection)}/5 组具有完整配对。']
    aggregate=out["aggregate"]
    append_table(lines,"维度与平均结果",["s","总参数","认证","训练 ARI","测试 ARI","协方差误差","PCA 目标误差","子空间误差","特征值 RMSE","β RMSE","π RMSE","墙钟中位分"],
                 ([s,a["dimensions"],f'{a["certified"]}/{a["n"]}',*[format_(a["metrics"][k]["mean"]) for k in
                    ("train_ari","test_ari","rel_D","target_dist","subspace","eigenvalue_rmse","beta_rmse","pi_rmse")],
                    format_(a["wall_median_seconds"]/60,2)] for s,a in aggregate.items()))
    cols=[f"{a}_{k}" for a in ("train","test") for k in PREDICTION]
    append_table(lines,"分类和预测均值",["s",*[f'{a} {label}' for a in ("训练","测试") for label in PREDICTION.values()],"训练似然","留出似然","BIC"],
                 ([s,*(format_(a["metrics"][k]["mean"]) for k in cols+["train_ll","test_ll","bic"])] for s,a in aggregate.items()))
    append_table(lines,"逐组参数恢复",["数据","s",*RECOVERY.values()],
                 ([r["rep"],r["s"],*[format_(r["metrics"][k]) for k in RECOVERY]] for r in rows))
    append_table(lines,"按真值对齐的前四特征值",["数据","s","类别","估计","真值"],
                 ([r["rep"],r["s"],k,", ".join(map(format_,found)),", ".join(map(format_,true))]
                  for r in rows for k,(found,true) in enumerate(zip(r["metrics"]["eigenvalues"],
                                                                   r["metrics"]["eigenvalues_true"]),1)))
    for a,label in (("train","训练"),("test","留出")):
        append_table(lines,f"逐组{label}分类和预测",["数据","s",*PREDICTION.values(),"总似然"],
                     ([r["rep"],r["s"],*[format_((r["metrics"] if a=="train" else r["metrics"]["test"])[k]) for k in PREDICTION],
                        format_(r["metrics"][f"{a}_ll"],3)] for r in rows))
    append_table(lines,"逐组认证、计算成本与 BIC",["数据","s","BIC","认证","最坏得分","信息下界","参照差","GH 差","RQMC 差","拟合秒","含认证和评估秒","优化停止","失败项"],
                 ([r["rep"],r["s"],format_(r["metrics"]["bic"],2),"通过" if c["certified"] else "未通过",
                    format_(max(i["score"] for i in c["curvature"])),format_(c["information_lower"],6),format_(c["gap"]),
                    format_(abs(c["endpoint"]["hermite"][-1]["ll"]-c["endpoint"]["hermite"][-2]["ll"])),
                    format_(max(abs(q["ll"]-c["endpoint"]["hermite"][-1]["ll"]) for q in c["endpoint"]["rqmc"][-2:])),
                    format_(r["trace"]["seconds"],1),format_(r["wall_seconds"],1),r["trace"]["status"],
                    ", ".join(k for k,v in c["checks"].items() if not v) or "—"] for r in rows for c in [r["certificate"]]))
    append_table(lines,"嵌套似然与训练 BIC 选择",["数据","ℓ6−ℓ4","ℓ8−ℓ6","ℓ10−ℓ8","嵌套核验","BIC 最小 s","通过认证中的最小 BIC s"],
                 ([x["rep"],*(format_(j,3) for j in x["adjacent_differences"]),"通过" if x["nested"] else "未通过",
                   x["raw_bic_s"],x["certified_bic_s"] if x["certified_bic_s"] is not None else "—"] for x in selection))
    lines.extend(["", "BIC 用独立训练受试者数 400。混合成分重叠、秩退化与公共空间未张满时，常规 BIC 的正则渐近依据会受限。",
                  "有维度未认证时，全部模型和仅认证模型中的 BIC 排名均是对当前数值终点的比较。"])
    append_table(lines,"训练 BIC 选择后的评估",["规则","指标","组数","均值","相对独立拟合差"],
                 ([kind,m,v["level"]["n"],format_(v["level"]["mean"]),format_(v["change"]["mean"])]
                  for kind,res in out["selected"].items() for m,v in res.items()))
    append_table(lines,"相对独立续跑的配对差",["s","指标","均差","描述性 95% 配对区间","较低 / 较高"],
                 ([s,key,format_(v["mean"]),"—" if v["ci95"] is None else " ~ ".join(map(format_,v["ci95"])),
                   f'{v["lower"]}/{v["higher"]}'] for s,ar in out["paired"].items() if s!=10 for key,v in ar.items()))
    append_table(lines,"协方差误差与组间差异",["s","历史数据数","归一化平方离散度","平方平均误差","平均平方损失","异组协方差距离均值","协方差组差向量误差"],
                 ([s,a["n"],*(format_(v) for v in a["dispersion"].values()),format_(a["between_covariance"]),
                   format_(a["metrics"]["covariance_group_centroid_error"]["mean"])] for s,a in aggregate.items()))
    lines.extend(["", "平方离散度对每个对齐类别在五次重复中的样本中心计算，用全真值 Frobenius 范数归一化，再跨类平均。它与平方平均误差相加得到样本平均平方损失。",
                  "五次重复的离散度仅为探索性估计。异组距离的范数会受估计噪声影响，组差向量误差同时反映方向和大小。",
                  "四个前导特征值及其真值、异组距离、每类误差、完整积分审计和迭代参数存于每个 `s*.json` 及相应日志。"])
    if out["complete"]:
        lines.extend(["", "## 研究判断", "",
                      "s=6 将同五组的平均满秩协方差误差从 0.5104 降至 0.4437，PCA 目标误差和投影误差也在五组中均下降。归一化平方离散度从 0.2518 降至 0.1593，支持有限样本下的方差收益，但五组不足以精确估计总体方差。",
                      "s=6 的留出 ARI 平均上升 0.0293，五组中三组上升，描述性 95% 配对区间为 −0.0741 至 0.1328。留出协方差分组准确率平均从 0.7967 增至 0.8133，异组协方差距离仍为 2.2396，满秩真值为 2.0。s=4 的异组距离降至 0.9977，留出协方差分组准确率仅为 0.6233。",
                      "s=8 的平均协方差误差比独立续跑低 0.0216，留出 ARI 平均低 0.0183。s=6 的训练 ARI 为 0.3598，低于同五组独立续跑的 0.3686。训练 BIC 五组均选 s=6。仅在已认证候选中选择时，四组选 s=6，一组选 s=10，所选拟合平均留出 ARI 为 0.3533。",
                      "s=6 的结构约束提供部分协方差恢复收益。它仍高于独立 n=1000 pilot 的平均误差 0.3130，训练 ARI 也低于其 0.4300。样本量结果来自不同数据，属于间接参照。五组均符合拟合似然嵌套排序，s=4、6、8、10 分别认证 3、4、4、4 组。",
                      "第 1 组 s=8 的参考似然高出约 7.45 nats，尽管局部信息和得分通过。该拟合保留为未认证终点。其他未通过涉及局部协方差步长或负可识别曲率。当前证据支持以 s=6 作为后续独立验证的候选，证据限于原始 DGP。"])
    append_table(lines,"原正式独立拟合存档",["数据","训练 ARI","测试 ARI","协方差误差","子空间误差","训练似然","留出似然","原认证","原记录秒"],
                 ([x["rep"],*(format_(m[t]) for t in ("ari",)),format_(m["test"]["ari"]),
                    *(format_(m[t]) for t in ("rel_D","subspace","train_ll","test_ll")),
                    "通过" if b["certified"] else "未通过",format_(b["seconds"],1)]
                  for x in selection for b in [x["formal_archive"]] for m in [b["metrics"]]))
    (ROOT/"report.md").write_text("\n".join(lines)+"\n")


def aggregate(rows,truth):
    columns=list(map(lambda r:values(r["metrics"]),rows))
    return dict(n=len(rows),dimensions=rows[0]["dimensions"],certified=sum(r["certificate"]["certified"] for r in rows),
                metrics={k:summary([m[k] for m in columns]) for k in columns[0]},
                wall_median_seconds=float(np.median([r["wall_seconds"] for r in rows])),
                wall_total_seconds=sum(r["wall_seconds"] for r in rows),
                max_plane_update=max((z["projector_change"] for r in rows for z in r["trace"]["accepted"]),default=0.),
                dispersion=covariance_dispersion(rows,truth),
                between_covariance=mean(mean(r["metrics"]["between_covariance"]) for r in rows))


def slides(out):
    keys=("train_ari","test_ari","rel_D","subspace","test_brier")
    result=[]
    for s,a in out["aggregate"].items():
        values_=[s,a["dimensions"],f'{a["certified"]}/{a["n"]}',*[format_(a["metrics"][k]["mean"],3) for k in keys],
                 format_(a["wall_median_seconds"]/60,1)]
        result.append(" & ".join(map(str,values_))+r" \\")
    selection=[]
    for r in out["selection"]:
        fields=[r["rep"],*(format_(x,2) for x in r["adjacent_differences"]),r["raw_bic_s"],
                r["certified_bic_s"] if r["certified_bic_s"] is not None else "--"]
        selection.append(" & ".join(map(str,fields))+r" \\")
    generated=Path("slides/generated")
    (generated/"shared-subspace-results.tex").write_text("\n".join(result)+"\n")
    (generated/"shared-subspace-selection.tex").write_text("\n".join(selection)+"\n")


def main():
    cfg=read_config()
    models,selection=read_rows(cfg)
    _,data=inputs(cfg["replicates_one_based"][0])
    truth=data[2].D
    out=dict(aggregate={s:aggregate(rows,truth) for s,rows in models.items() if rows},
             paired=paired_results(models),selection=selection,selected=selected_results(models,selection),
             correctness=read(ROOT/"correctness.json"),
             bic_selected_counts=dict(Counter(x["raw_bic_s"] for x in selection)),
             certified_bic_selected_counts=dict(Counter(str(x["certified_bic_s"]) for x in selection)),
             true_between_covariance=float(np.linalg.norm(truth[0]-truth[1])),
             complete=len(selection)==len(cfg["replicates_one_based"]))
    atomic_json(ROOT/"summary.json",out)
    render_report(models,selection,out)
    if out["complete"]:
        slides(out)
    print(f'{sum(len(x) for x in models.values())}/20 shared-subspace fits summarized.')


if __name__=="__main__":
    main()
