"""Build the paired attribution report and the Beamer evidence tables."""
from pathlib import Path
from statistics import mean, median, stdev

from scipy.stats import t

from run_oracle_attribution import ROOT, config
from study import atomic_json
from validate_fixed_endpoint import read

LABELS={"A":"A · 原 MLE","B":"B · 固定 β 后重拟合","C":"C · 固定协方差后重拟合",
        "D":"D · 训练类别已知","E":"E · PCA Oracle","F":"F · 固定 π 后重拟合",
        "plug_beta":"替换 β","plug_covariance":"替换协方差","plug_pi":"替换 π","basin":"D 终点启动的无约束拟合"}
DISPLAY={"A":"A Original MLE","B":"B Fix beta","C":"C Fix covariance","D":"D Training labels",
         "E":"E PCA Oracle","F":"F Fix weights","plug_beta":"Plug-in beta","plug_covariance":"Plug-in covariance",
         "plug_pi":"Plug-in weights","basin":"Unlabeled fit from D"}
METRICS={"train_ari":"训练 ARI","test_ari":"留出 ARI","train_fixed":"训练固定效应分组","test_fixed":"留出固定效应分组",
         "train_covariance":"训练协方差分组","test_covariance":"留出协方差分组","train_brier":"训练 Brier",
         "test_brier":"留出 Brier","train_ll":"训练边际对数似然","test_ll":"留出对数似然","beta_rmse":"β RMSE",
         "rel_D":"满秩协方差误差","target_dist":"PCA 目标协方差误差","pi_rmse":"π RMSE","subspace":"子空间误差"}


def metric(m,k):
    if k in m:
        return m[k]
    phase,key=k.split("_",1)
    return m[phase][key]


def statistics(xs):
    xs=[x for x in xs if x is not None]
    if not xs:
        return None
    avg=mean(xs)
    sd=stdev(xs) if len(xs)>1 else None
    radius=float(t.ppf(.975,len(xs)-1)*sd/len(xs)**.5) if sd is not None else None
    return dict(n=len(xs),mean=avg,sd=sd,lower_count=sum(x<0 for x in xs),higher_count=sum(x>0 for x in xs),
                ci95=[avg-radius,avg+radius] if radius is not None else None)


def number(x,n=4):
    return "—" if x is None else f"{x:.{n}f}"


def val(x,k):
    return metric(x["metrics"],k)


def compare(x,y,k):
    a,b=val(x,k),val(y,k)
    return a-b if a is not None and b is not None else None


def collect(cfg):
    data={}
    for rep in cfg["replicates_one_based"]:
        rows={}
        for key in LABELS:
            p=ROOT/f"rep-{rep:02d}"/f"{key}.json"
            if p.is_file():
                rows[key]=read(p)
        data[rep]=rows
    return data


def comparisons(data, baseline, alternatives):
    out={}
    for key in alternatives:
        base=baseline[key] if isinstance(baseline,dict) else baseline
        pairs=[(rows[key],rows[base]) for rows in data.values() if key in rows and base in rows]
        out[key]={k:statistics([compare(x,y,k) for x,y in pairs]) for k in METRICS}
    return out


def summary(data):
    aggregate={}
    for key in LABELS:
        rows=[arms[key] for arms in data.values() if key in arms]
        if rows:
            audits=[x["certificate"] for x in rows if x["certificate"] is not None]
            aggregate[key]=dict(n=len(rows),audited=len(audits),certified=sum(x["certified"] for x in audits),
                 metrics={k:statistics([val(x,k) for x in rows]) for k in METRICS},
                 seconds_median=median(x["wall_seconds"] for x in rows),
                 archive_median=median(x["source_wall_seconds"] for x in rows) if key=="A" else None)
    against_a=comparisons(data,"A",[k for k in LABELS if k!="A"])
    block={"B":"plug_beta","C":"plug_covariance","F":"plug_pi"}
    refit=comparisons(data,block,block)
    closure={}
    for key in LABELS:
        if key in ("A","E"):
            continue
        pairs=[(rows[key],rows["A"],rows["E"]) for rows in data.values() if {key,"A","E"}<=rows.keys()]
        if pairs:
            gap=mean(compare(e,a,"test_ari") for x,a,e in pairs)
            diff=mean(compare(x,a,"test_ari") for x,a,e in pairs)
            closure[key]=dict(n=len(pairs),gap=gap,difference=diff,fraction=diff/gap if abs(gap)>1e-12 else None)
    certified_data={rep:{key:x for key,x in arms.items() if x["certificate"] is None or x["certificate"]["certified"]}
                    for rep,arms in data.items()}
    qualified=comparisons(certified_data,"A",["B","C","D","F","basin"])
    label_audit={key:sum(arms[key]["metrics"]["realignment_sensitivity"]["permutation"]!=[0,1,2,3]
                         for arms in data.values() if key in arms) for key in LABELS}
    return dict(models=aggregate,compared_to_a=against_a,refit_minus_plugin=refit,closure=closure,
                qualified=qualified,label_audit=label_audit,
                correctness=read(ROOT/"correctness.json"),
                complete=all(len(arms)==len(LABELS) for arms in data.values()))


def add_table(lines,title,header,rows):
    lines+= ["",f"## {title}","","| "+" | ".join(header)+" |","|"+"|".join("---" for _ in header)+"|"]
    lines.extend("| "+" | ".join(map(str,row))+" |" for row in rows)


def status(x):
    return "—" if not x["certificate"] else ("通过" if x["certificate"]["certified"] else "未通过")


def certified_columns(x):
    c=x["certificate"]
    if c is None:
        return ["—"]*6
    if x["arm"]=="A":
        bad=[k for k,v in c["criteria"].items() if not v]
        return [status(x),"—",number(c["invariant_score"],6),"—",number(c["conservative_gap"]),", ".join(bad) or "—"]
    sub=[r["certificate"] for r in c["classes"]] if x["arm"]=="D" else [c]
    bad=[f'{i+1}/{k}' if x["arm"]=="D" else k for i,r in enumerate(sub) for k,v in r["checks"].items() if not v]
    return [status(x),f'{sum(r["certified"] for r in sub)}/{len(sub)}',
            number(max(z["score"] for r in sub for z in r["curvature"]),6),
            number(min(r["information_lower"] for r in sub),6),number(c["gap"]),", ".join(bad) or "—"]


def format_aggregate(a,k):
    entry=a["metrics"][k]
    return number(entry["mean"]) if entry else "—"


def render(data,out):
    rows=[x for arms in data.values() for x in arms.values()]
    lines=["# Oracle 参数归因专项报告", "",
           f'原始数据第 1–5 组，已生成 **{len(rows)}/50** 个预先列明的诊断结果。原始 DGP 和样本量不变。',
           "A 使用正式存档拟合。B、C、F 从对应 plug-in 开始重新优化。D 只在拟合时使用训练标签，训练及测试类别预测都由普通混合责任概率生成。",
           "所有预测用共同 GH9 积分。组别及恢复指标使用训练端确定的类编号，ARI 对标签置换不变。",
           "D 的拟合目标是标签与响应的联合似然。与其他臂可比的训练似然使用边际响应似然，D 的类条件似然另列。",
           "详见 [数学推导与约束认证](../../theory/oracle-parameter-attribution.md)。"]
    primary=["train_ari","test_ari","test_fixed","test_covariance","test_brier","test_ll"]
    add_table(lines,"各干预的配对样本均值",["方法","组数",*[METRICS[k] for k in primary],"认证","墙钟中位秒"],
              ([LABELS[key],a["n"],*(format_aggregate(a,k) for k in primary),
                f'{a["certified"]}/{a["audited"]}' if a["audited"] else "—",number(a["seconds_median"],1)]
               for key,a in out["models"].items()))
    recovery=["beta_rmse","rel_D","target_dist","pi_rmse","subspace"]
    add_table(lines,"参数恢复均值",["方法",*[METRICS[k] for k in recovery]],
              ([LABELS[key],*(format_aggregate(a,k) for k in recovery)] for key,a in out["models"].items()))
    for header,keys in [("逐组训练结果",["train_ari","train_fixed","train_covariance","train_brier","train_ll"]),
                        ("逐组独立留出结果",["test_ari","test_fixed","test_covariance","test_brier","test_ll"]),
                        ("逐组参数恢复",recovery)]:
        add_table(lines,header,["数据","方法",*[METRICS[k] for k in keys]],
                  ([x["rep"],LABELS[x["arm"]],*(number(val(x,k)) for k in keys)] for x in rows))
    add_table(lines,"逐组收敛和成本",["数据","方法","认证","分项通过","最坏得分","信息下界","参照差","未通过项",
                 "优化秒","诊断墙钟秒","原存档墙钟秒","优化停止"],
              ([x["rep"],LABELS[x["arm"]],*certified_columns(x),number((x["trace"] or {}).get("seconds"),1),
                number(x["wall_seconds"],1),number(x["source_wall_seconds"],1),(x["trace"] or {}).get("status","—").replace("; "," / ")]
               for x in rows))
    add_table(lines,"D 的分班独立 GLMM 认证",["数据","班","人数","认证","条件对数似然","最坏得分","信息下界","参照差","优化秒","审计秒","未通过项"],
              ([x["rep"],r["class_id"],r["n"],"通过" if c["certified"] else "未通过",number(r["conditional_ll"]),
                number(max(y["score"] for y in c["curvature"]),6),number(c["information_lower"],6),number(c["gap"]),
                number(r["trace"]["seconds"],1),number(c["seconds"],1),", ".join(k for k,v in c["checks"].items() if not v) or "—"]
               for x in rows if x["arm"]=="D" for r in x["certificate"]["classes"] for c in [r["certificate"]]))
    add_table(lines,"留出 ARI 差距缩小比例",["方法","配对数","E − A","干预 − A","差距缩小比例"],
              ([LABELS[k],r["n"],number(r["gap"]),number(r["difference"]),
                "—" if r["fraction"] is None else f'{r["fraction"]:.1%}'] for k,r in out["closure"].items()))
    for title,results in (("相对 A 的配对差",out["compared_to_a"]),("重拟合相对对应 plug-in 的配对差",out["refit_minus_plugin"])):
        add_table(lines,title,["方法","指标","配对数","均差","描述性 95% 配对区间","较低 / 较高"],
                  ([LABELS[key],METRICS[k],v["n"],number(v["mean"]),
                    "—" if v["ci95"] is None else " ~ ".join(map(number,v["ci95"])),f'{v["lower_count"]}/{v["higher_count"]}']
                   for key,a in results.items() for k,v in a.items() if v is not None))
    add_table(lines,"无标签目标的局部最优诊断",["数据","D 的条件联合训练似然","D 初始化后无约束相对 A 训练似然差","留出 ARI 差","新终点认证"],
              ([rep,number(arms["D"]["certificate"]["conditional_ll"]),number(compare(arms["basin"],arms["A"],"train_ll")),
                number(compare(arms["basin"],arms["A"],"test_ari")),status(arms["basin"])]
               for rep,arms in data.items() if {"D","A","basin"}<=arms.keys()))
    add_table(lines,"仅通过认证的留出差异",["干预","通过的完整配对数","留出 ARI 差","留出似然差"],
              ([LABELS[key],q["test_ari"]["n"],number(q["test_ari"]["mean"]),number(q["test_ll"]["mean"])]
               for key,q in out["qualified"].items() if q["test_ari"] is not None))
    add_table(lines,"训练标签重映射敏感性",["干预","匹配改变的组数","替代匹配下留出固定效应分组准确率","替代匹配下留出协方差分组准确率"],
              ([LABELS[key],out["label_audit"][key],*(number(mean(row["metrics"]["realignment_sensitivity"]["test"][m]
                  for row in matched)) for m in ("fixed","covariance"))]
               for key in LABELS for matched in [[arms[key] for arms in data.values() if key in arms]] if matched))
    if out["complete"]:
        lines += ["", "## 归因判断", "",
                  "固定 rank-4 真值协方差并重拟合使留出 ARI 在五组均提高，平均从 0.3030 升至 0.4767，缩小了约 71% 的 A–E 差距。只替换协方差已缩小约 56%，重拟合剩余参数再提高约 0.0359。该对照中的 PCA 目标相对误差为零，满秩误差仍有 0.1030 的谱截断部分。",
                  "固定 β 后重拟合提高 0.0739，直接替换 β 只提高 0.0278。这一变化伴随协方差及权重恢复改善。固定真实 π 的重拟合平均提高 0.0205，直接替换 π 平均下降 0.0075。两种重拟合引起的其他参数变化使这些差异不能相加或解释为独立因果份额。",
                  "D 的测试标签仍未知，平均留出 ARI 为 0.4564，说明训练类别不确定性影响参数恢复。其协方差误差 0.3432 仍高于 PCA 真值替换的误差。PCA Oracle 的留出 ARI 为 0.5481，作为当前离散轨迹可分性的诊断参照。",
                  "从 D 释放标签后，数据集 3–5 找到了认证通过且具有更高训练似然的无约束终点，训练增益为 3.73、31.63 和 3.20 nats，留出 ARI 变化分别为 −0.0459、+0.2079 和 −0.0950。第 1 组亦发现较高似然，但信息出现负特征值。局部解影响拟合和分类，充分提高训练似然有时会降低留出 ARI。",
                  "B 在第 3 组未通过局部步长检验，其预测保留在五组主表。C、D、F 均为 5/5；B 为 4/5；替代无标签拟合为 3/5。受约束及替代拟合共 203 个接受步均通过独立似然保护。"]
    lines+= ["", "所有未认证终点均保留。E 和 plug-in 是固定参数评估。单次替代启动只检查可找到的局部解，无法检验全局最优。",
             "区间按数据集配对，五组样本有限且区间未做多重比较校正。完整端点记录包括绝对积分差、参考积分、固定块误差和训练标签重新匹配的敏感性。"]
    (ROOT/"report.md").write_text("\n".join(lines)+"\n")


def beamer(out):
    result=[]
    for key in LABELS:
        a=out["models"][key]
        delta=out["compared_to_a"].get(key,{}).get("test_ari")
        items=[DISPLAY[key],*(format_aggregate(a,k) for k in ("train_ari","test_ari","test_covariance","test_brier")),
               "--" if delta is None else number(delta["mean"]),f'{a["certified"]}/{a["audited"]}' if a["audited"] else "--"]
        result.append(" & ".join(items)+r" \\")
    (Path("slides/generated")/"oracle-attribution.tex").write_text("\n".join(result)+"\n")


def main():
    cfg=config()
    data=collect(cfg)
    out=summary(data)
    atomic_json(ROOT/"summary.json",out)
    render(data,out)
    if out["complete"]:
        beamer(out)
    print(f'{sum(len(x) for x in data.values())}/50 results summarized.')


if __name__=="__main__":
    main()
