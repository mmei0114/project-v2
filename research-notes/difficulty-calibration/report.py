"""Summarize the complete search and separately held confirmation data."""
from collections import Counter
from statistics import mean,stdev

import numpy as np
from scipy.stats import t

from run import PREVIOUS,ROOT,SPEC,observations,read
from study import atomic_json

NAMES={"ari":"四类 ARI","accuracy":"四类准确率","fixed":"固定效应分组准确率",
       "covariance_ari":"协方差分组 ARI","covariance_accuracy":"协方差分组准确率",
       "entropy":"后验熵","max_posterior":"平均最大后验","brier":"Brier"}
KEYS=tuple(NAMES)
LATENT=tuple(k for k in KEYS if k not in ("ari","accuracy","fixed"))


def desc(x):
    return dict(mean=mean(x),sd=stdev(x),ci95=(mean(x)+np.array([-1.,1.])*t.ppf(.975,len(x)-1)*stdev(x)/np.sqrt(len(x))).tolist(),
                n=len(x),positive=sum(a>0 for a in x),negative=sum(a<0 for a in x))


def matrix(x):
    return " / ".join(", ".join(map(str,a)) for a in x)


def num(x):
    return f"{x:.4f}"


def with_sd(a):
    return f'{a["mean"]:.4f} ± {a["sd"]:.4f}'


def div(lines,title,header,rows):
    lines.extend(["",f"## {title}","","| "+" | ".join(header)+" |","|"+"|".join("---" for _ in header)+"|"])
    lines.extend("| "+" | ".join(map(str,row))+" |" for row in rows)


def audit(group,key):
    reports=[r["precision"][key] for r in group]
    last=[x for a in reports for x in a["history"][-1]["checks"].values()]
    return dict(passed=sum(a["passed"] for a in reports),n=len(group),
                budgets=dict(Counter(a.get("chosen_power",a.get("chosen_hermite")) for a in reports)),
                mean_probability_max=max(x["mean_abs_probability_difference"] for x in last),
                max_map_disagreement=max(x["map_disagreement"] for x in last),
                max_ll_per_subject=max(x["absolute_ll_difference_per_subject"] for x in last))


def summary(data,methods):
    result={}
    for k,g in data.items():
        result[k]={method:{m:desc([x[method][m] for x in g]) for m in (LATENT if method=="latent" else KEYS)}
                   for method in methods}
        result[k].update(saturation={e:desc([x["conditional"]["tails"][e] for x in g]) for e in ("0.01","0.05","0.1")},
                         conditional_quantiles=[mean(x["conditional"]["quantiles"][j] for x in g) for j in range(9)],
                         conditional_001_by_fixed=[[x["conditional_by_fixed"][str(k)]["tails"]["0.01"] for k in (0,1)] for x in g],
                         precision={m:audit(g,m) for m in methods if m!="latent"})
    return result


def differences(data,methods,pairs):
    return {f"{a} minus {b}":{m:{k:desc([x[m][k]-y[m][k] for x,y in zip(data[a],data[b])])
            for k in (LATENT if m=="latent" else KEYS)} for m in methods} for a,b in pairs}


def verdict(s,cfg):
    lim=cfg["easy"]
    get=lambda arm,key:s[arm][key]["mean"]
    gap=abs(get("full","ari")-get("pca","ari"))
    checks=dict(full_ari=get("full","ari")>=lim["ari"],pca_ari=get("pca","ari")>=lim["ari"],
                fixed=min(get(m,"fixed") for m in ("full","pca"))>=lim["fixed_accuracy"],
                covariance=min(get(m,"covariance_accuracy") for m in ("full","pca"))>=lim["covariance_accuracy"],
                saturation=s["saturation"]["0.01"]["mean"]<=lim["max_mean_conditional_extreme"],
                ari_gap=gap<=lim["max_ari_gap"],
                integration=all(x["n"]==x["passed"] for x in s["precision"].values()))
    return dict(checks=checks,qualified=all(checks.values()),ari_gap=gap)


def rows_for(lines,data,methods,label):
    for m in methods:
        keys=LATENT if m=="latent" else KEYS
        div(lines,f"{label}逐组 {m} Oracle",["场景","组",*[NAMES[k] for k in keys]],
            ([k,r["rep"],*(num(r[m][a]) for a in keys)] for k,g in data.items() for r in g))
        confusion=("covariance_confusion",) if m=="latent" else ("confusion","fixed_confusion","covariance_confusion")
        div(lines,f"{label} {m} Oracle 混淆矩阵",["场景","组",*(["协方差二类"] if m=="latent" else ["四类","固定效应二类","协方差二类"])],
            ([name,rep,*[matrix(z) for z in a]] for name,g in data.items() for rep,a in
             ([(r["rep"],[r[m][k] for k in confusion]) for r in g]+
              [("合计",[np.sum([r[m][k] for r in g],axis=0).tolist() for k in confusion])])))
    div(lines,f"{label}逐组响应概率尾部",["场景","组","低于 .01 或高于 .99","低于 .05 或高于 .95","低于 .1 或高于 .9",
         "固定效应组 1 极端比例","固定效应组 2 极端比例","响应均值","耗时秒"],
        ([k,r["rep"],*(num(r["conditional"]["tails"][e]) for e in ("0.01","0.05","0.1")),
          *(num(r["conditional_by_fixed"][str(i)]["tails"]["0.01"]) for i in (0,1)),
          num(r["response_mean"]),f'{r["seconds"]:.1f}'] for k,g in data.items() for r in g))


def main():
    cfg=read(SPEC)
    design=read(ROOT/"design.json")["scenarios"]
    chosen=read(ROOT/"selection.json")
    pick=[chosen[k] for k in ("primary","moderate","alternative")]
    search=observations("search",list(design),cfg)
    confirmation=observations("confirmation",pick,cfg)
    m1,m2=summary(search,["pca"]),summary(confirmation,["full","pca","latent"])
    search_diff=differences(search,["pca"],[(f"{s}-g{g:.1f}",f"{s}-g1.0") for s in "BEF" for g in cfg["gammas"][1:]]+
                            [(f"{s}-g{g:.1f}",f"B-g{g:.1f}") for s in "EF" for g in cfg["gammas"]])
    validation_diff=differences(confirmation,["full","pca","latent"],[(pick[i],pick[j]) for i,j in ((0,1),(2,1),(0,2))])
    rank={k:{x:desc([r["pca"][x]-r["full"][x] for r in g]) for x in KEYS} for k,g in confirmation.items()}
    decisions={k:verdict(v,cfg) for k,v in m2.items()}
    hard=read(PREVIOUS)["means"]["A"]
    atomic_json(ROOT/"summary.json",dict(search=m1,confirmation=m2,selection=chosen,
                search_differences=search_diff,confirmation_differences=validation_diff,rank_penalty=rank,decisions=decisions,hard=hard))
    lines=["# 模拟难度校准 Oracle 报告","","第一阶段 12 个组合 × 3 组配对数据。第二阶段 3 个锁定组合 × 5 组独立于搜索的配对数据。",
           "阶段间种子不交叉。真实类标签只参与 Oracle 评分，不使用任何实际估计结果筛选。没有 MLE 拟合。",
           "[数学推导](../../theory/difficulty-calibration.md) · [预设配置](../../research-notes/difficulty-calibration/config.json)","","## 搜索后锁定的复核方案","",
           f'- Easy 主候选：{pick[0]}。Moderate 候选：{pick[1]}。不同协方差族的替代候选：{pick[2]}。',
           "- 所有组合按预设阈值和复杂度顺序筛选。锁定记录存于 selection.json。"]
    div(lines,"阶段一 PCA Oracle 均值与跨重复标准差",["组合",*[NAMES[k] for k in KEYS],"积分通过数"],
        ([k,*(with_sd(g["pca"][a]) for a in KEYS),f'{g["precision"]["pca"]["passed"]}/3'] for k,g in m1.items()))
    div(lines,"阶段二轨迹 Oracle 均值与跨重复标准差",["组合","Oracle",*[NAMES[k] for k in KEYS],"ARI 95% 区间"],
        ([k,m,*(with_sd(g[m][a]) for a in KEYS)," ~ ".join(map(num,g[m]["ari"]["ci95"]))]
         for k,g in m2.items() for m in ("full","pca")))
    div(lines,"阶段二潜在效应 Oracle 均值与标准差",["组合",*[NAMES[k] for k in LATENT]],
        ([k,*(with_sd(g["latent"][a]) for a in LATENT)] for k,g in m2.items()))
    div(lines,"Easy 复核目标",["组合","结论","未满足目标","Full/PCA ARI 绝对差"],
        ([k,"达到" if a["qualified"] else "未完全达到",", ".join(x for x,v in a["checks"].items() if not v) or "—",
          num(a["ari_gap"])] for k,a in decisions.items()))
    div(lines,"谱与单访视边际检查",["组合","两组谱","迹","谱间隙","主角 (°)","PCA 解释比例","最大方差差","同固定效应最大概率差"],
        ([k," / ".join(", ".join(map(num,x)) for x in a["pair_spectra"]),f'{a["trace"]:.10f}',num(min(a["spectral_gap"])),
          ", ".join(f"{x:.0f}" for x in a["principal_angles"]),num(a["pca_variance_fraction"]),
          f'{a["variance_error"]:.1e}',f'{a["marginal_error"]:.1e}'] for k,a in design.items()))
    div(lines,"响应概率分布与饱和",["组合","边际概率最小至最大","理论条件极端比例","搜索条件极端比例","搜索条件 .05/.95 尾部",
         "搜索条件 .10/.90 尾部","搜索条件 p01 / p50 / p99"],
        ([k,f'{num(a["model_marginal_probabilities"]["quantiles"][0])} ~ {num(a["model_marginal_probabilities"]["quantiles"][-1])}',
           num(a["expected_conditional_tails"]["0.01"]),*(num(m1[k]["saturation"][e]["mean"]) for e in ("0.01","0.05","0.1")),
           " / ".join(num(m1[k]["conditional_quantiles"][j]) for j in (1,4,7))] for k,a in design.items()))
    rows_for(lines,search,["pca"],"搜索")
    rows_for(lines,confirmation,["full","pca","latent"],"复核")
    for title,result in (("阶段一的配对差",search_diff),("阶段二的配对差",validation_diff)):
        div(lines,title,["对比","Oracle","指标","均差","描述性 95% 区间","上升 / 下降组数"],
            ([ab,m,NAMES[k],num(a["mean"])," ~ ".join(map(num,a["ci95"])),f'{a["positive"]}/{a["negative"]}']
             for ab,g in result.items() for m,values in g.items() for k,a in values.items()))
    div(lines,"同一复核数据的 PCA Oracle 减 Full Oracle",["场景","指标","均差","描述性 95% 区间"],
        ([x,NAMES[k],num(a["mean"])," ~ ".join(map(num,a["ci95"]))] for x,g in rank.items() for k,a in g.items()))
    div(lines,"严格数值复核",["阶段","组合","Oracle","通过数","最终预算分布","最大平均概率差","最大 MAP 分歧","最大每人 LL 差"],
        ([phase,k,m,f'{a["passed"]}/{a["n"]}',", ".join(f'{x}:{n}' for x,n in a["budgets"].items()),
          f'{a["mean_probability_max"]:.2g}',num(a["max_map_disagreement"]),f'{a["max_ll_per_subject"]:.3g}']
         for phase,model in (("搜索",m1),("复核",m2)) for k,g in model.items() for m,a in g["precision"].items()))
    lines+=["","全部混淆矩阵的行是真值，列是独立的 MAP 决策。复核的 t 区间以数据集为单位，未调整多重比较。四类与二类熵或 Brier 不直接相比较。"]
    note=ROOT/"interpretation.md"
    if note.exists():
        lines+=["",note.read_text().strip()]
    (ROOT/"report.md").write_text("\n".join(lines)+"\n")
    print(f'{sum(len(g) for g in search.values())} search and {sum(len(g) for g in confirmation.values())} independent confirmation records.',flush=True)


if __name__=="__main__":
    main()
