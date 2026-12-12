"""Build paired statistical summaries and reusable report assets."""
from collections import Counter
from functools import lru_cache
import csv
import sys
from statistics import mean

import numpy as np

from common import CONF,HERE,MAIN,ROOT,digest,load,read,source,task_path,write

old=load("frozen_statistics",HERE.parent/"period3-final-1000"/"summarize.py")
stat=old.stats
CORE=("ari","accuracy","fixed","covariance","brier","classification_log_score","log_per_subject","entropy")
REC=("full_relative","pca_relative","nonzero_contrast_error","projection","beta_rmse","pi_rmse","longitudinal_relative")


def fmt(value):
    return "—" if value is None else f"{value:.5g}"


def row_summary(rows,fn,planned):
    return stat([fn(r) for r in rows],planned)


def points(base, split):
    return baselines(base["meta"]["rep"],split)


@lru_cache
def baselines(rep,split):
    base=read(source(rep)/"evaluation.json")
    row=base["assessment"][split]["mle"].copy()
    with np.load(source(base["meta"]["rep"])/"predictions.npz") as d:
        prob,labels=d[f"{split}_mle"],d[f"{split}_y"]
        row["classification_log_score"]=float(-np.log(prob[np.arange(len(labels)),labels].clip(1e-300)).mean())
    return row


def summarize(rows,base,planned):
    metrics={}
    for split in ("train","test"):
        metrics[split]={}
        for k in (*CORE,"fixed_partition_ari","covariance_partition_ari"):
            m=[r["metrics"][split].get(k) for r in rows]
            log_comparable=k!="log_per_subject" or all(r["job"]["tag"] not in ("T25","irregular","poisson","nb") for r in rows)
            delta=[x-points(base[r["job"]["rep"]],split)[k] for r,x in zip(rows,m)
                   if x is not None and k in CORE and log_comparable and k in points(base[r["job"]["rep"]],split)]
            metrics[split][k]=dict(values=stat(m,planned),paired=stat(delta,planned),paired_values=delta)
    recovery={}
    for k in REC:
        vals=[r.get("covariance",r.get("recovery",{})).get(k) for r in rows]
        diff=[v-base[r["job"]["rep"]]["recovery"][k] for r,v in zip(rows,vals)
              if v is not None and base[r["job"]["rep"]]["recovery"].get(k) is not None]
        recovery[k]=dict(values=stat(vals,planned),paired=stat(diff,planned))
    full=[(r["oracle"]["test_full"],r["oracle"]["test_pca"],r["metrics"]["test"]["ari"]) for r in rows if "oracle" in r]
    return dict(metrics=metrics,recovery=recovery,n=len(rows),
                certified=old.rate(sum(r.get("certified") is True for r in rows),sum("certified" in r for r in rows)),
                fit_gap=stat([a["metrics"]["ari"]-m for _,a,m in full if a["passed"]],planned),
                truncation=stat([a["metrics"]["ari"]-b["metrics"]["ari"] for a,b,_ in full if a["passed"] and b["passed"]],planned),
                runtime=stat([r.get("runtime",r.get("profile",{}).get("wall_seconds",r.get("seconds"))) for r in rows],planned))


def multistart(rows,pilot_ids):
    result={}
    for rep in pilot_ids:
        f=read(source(rep)/"fit.json")
        vals=f["likelihood"]["hermite"][-1:]+f["likelihood"]["rqmc"][-2:]
        original=dict(start=0,ll=f["likelihood"]["hermite"][-1]["ll"],passed=f["certificate"]["certified"],
                      values=[v["ll"] for v in vals],ari=f["assessment"]["test"]["mle"]["ari"],
                      covariance=f["parameters"]["full_relative"],p=f["aligned"],seconds=f["profile"]["wall_seconds"])
        alternatives=[]
        for x in rows:
            if x["job"]["rep"]!=rep:
                continue
            a=read(task_path(x["job"])/"certificate.json")["likelihood"]
            terminal=a["hermite"][-1:]+a["rqmc"][-2:]
            alternatives.append(dict(start=int(x["job"]["tag"]),ll=x["ll"],passed=x["certified"],
                values=[v["ll"] for v in terminal],ari=x["metrics"]["test"]["ari"],
                covariance=x["covariance"]["full_relative"],p=x["aligned"],seconds=x["profile"]["wall_seconds"]))
        candidates=[x for x in [original,*alternatives] if x["passed"]]
        top=max(candidates,key=lambda x:x["ll"]) if candidates else None
        # Certified terminal integration ranges define a conservative tie set.
        ties=[v for v in candidates if max(v["values"])>=min(top["values"])] if top else []
        selected=min(ties,key=lambda x:x["start"]) if ties else None
        if selected:
            aligned_distance={}
            for v in [original,*alternatives]:
                a,b=(np.asarray(p["A"]) for p in (v["p"],selected["p"]))
                a,b=a@a.swapaxes(-2,-1),b@b.swapaxes(-2,-1)
                aligned_distance[str(v["start"])]=dict(covariance=float(np.linalg.norm(a-b)),
                     beta=float(np.linalg.norm(np.asarray(v["p"]["beta"])-selected["p"]["beta"])),
                     pi=float(np.linalg.norm(np.asarray(v["p"]["pi"])-selected["p"]["pi"])))
        else:
            aligned_distance={}
        result[str(rep)]=dict(candidates=[original,*alternatives],winner=selected["start"] if selected else None,
                              ties=[v["start"] for v in ties],aligned_distances=aligned_distance,
                              delta={k:selected[k]-original[k] for k in ("ll","covariance","ari")} if selected else {})
    return result


def partition(rows, planned):
    """Summarize the native K-class partition without forcing a four-way label permutation."""
    result={"assignments":[],"class_pair_shared_component":{}}
    for r in rows:
        test=r["metrics"]["test"]
        counts=np.array(test["confusion_native"])
        props=counts / np.maximum(counts.sum(axis=1,keepdims=True),1)
        result["assignments"].append(dict(rep=r["job"]["rep"],mixing_weights=r["aligned"]["pi"],
             fitted_component_hard_count=counts.sum(axis=0).tolist(),test=test,
             class_pair_shared_component=(props@props.T).tolist()))
    for k in ("fixed_partition_ari","covariance_partition_ari"):
        result[k]=stat([r["metrics"]["test"][k] for r in rows],planned)
    for a in range(4):
        for b in range(a+1,4):
            vals=[r["class_pair_shared_component"][a][b] for r in result["assignments"]]
            result["class_pair_shared_component"][f"{a+1}–{b+1}"]=stat(vals,planned)
    result["empty_fitted_component_cases"]=old.rate(sum(0 in x["fitted_component_hard_count"] for x in result["assignments"]),len(rows))
    return result


def costs(items, inventory):
    groups={}
    for j in inventory:
        key=j["module"] if j["module"] in ("analysis","kmeans","multistart") else j["module"]+"/"+j["tag"]
        groups.setdefault(key,[]).append(j)
    out={}
    for key,jobs in groups.items():
        cases=[(items[j["id"]],read(task_path(j)/"status.json")) for j in jobs if j["id"] in items]
        phases={}
        for record,_ in cases:
            for phase in record.get("profile",{}).get("phases",[]):
                phases.setdefault(phase["name"],[]).append(phase["wall_seconds"])
        out[key]=dict(wall_seconds=stat([status["seconds"] for _,status in cases],len(jobs)),
              peak_gib=stat([float(p)/2**30 if p is not None else None for r,_ in cases
                  for p in [r.get("peak_rss",r.get("profile",{}).get("peak_rss_bytes"))]],len(jobs)),
              phases={k:stat(v,len(jobs)) for k,v in phases.items()})
    return out


def coverage(rows,planned):
    out={}
    for name in ("beta","pi","cov_full","cov_pca","pattern_full","pattern_pca"):
        for level in ("0.9","0.95"):
            k=f"{name}/{level}"
            def entry(r): return r["coverage"][name][level]
            obj={m:row_summary(rows,lambda r:entry(r)[m],planned) for m in ("coverage","mean_width")}
            obj["classes"]={str(j+1):{m:row_summary(rows,lambda r:float(np.mean(entry(r)[column][j])),planned)
                                      for m,column in (("coverage","hit"),("mean_width","width"))} for j in range(4)}
            for band in ("diagonal","off_diagonal"):
                if name.startswith("cov"):
                    obj[band]={m:row_summary(rows,lambda r:entry(r)[band][m],planned) for m in ("coverage","mean_width")}
            out[k]=obj
    return out


def summarize_rank(rows,ids,base):
    design=read(MAIN/"truth/design.json")
    spectrum=np.asarray(design["eigenvalues"])
    out={}
    for rank in (2,4,6,8,10):
        r=[x for x in rows if x["rank"]==rank]
        new=rank not in (4,10)
        method="pca" if rank==4 else "full"
        values={p:({x["job"]["rep"]:x["splits"][p]["metrics"] for x in r if x["splits"][p]["audit"]["passed"]} if new else
                    {i:base[i]["assessment"][p][method] for i in ids if base[i]["oracle_precision"][p][method]})
                for p in ("train","test")}
        scores={p:{k:stat([m.get(k) for m in v.values()],10) for k in CORE} for p,v in values.items()}
        contrasts={p:stat([m["ari"]-base[i]["assessment"][p]["pca"]["ari"] for i,m in v.items()
                           if base[i]["oracle_precision"][p]["pca"]],10) for p,v in values.items()}
        dims=10*rank-rank*(rank-1)//2
        archived_seconds=[]
        if not new:
            name="pca" if rank==4 else "full"
            archives=[read(source(i)/"oracle.json") for i in ids]
            archived_seconds=[sum(x["seconds"][p][name] for p in ("train","test")) for x in archives]
        out[str(rank)]=dict(scores=scores,paired_ari_vs_rank4=contrasts,considered=len(r) if new else len(ids),spectrum=spectrum.tolist(),
                      explained=(spectrum[:,:rank].sum(1)/spectrum.sum(1)).tolist(),
                      truncation=(np.linalg.norm(spectrum[:,rank:],axis=1)/np.linalg.norm(spectrum,axis=1)).tolist(),
                      parameters=3+4*(12+dims),covariance_parameters=dims,
                      runtime=stat([x["runtime"] for x in r] if new else archived_seconds,10),
                      failed=[dict(rep=x["job"]["rep"],splits={s:v["audit"].get("reason","quadrature disagreement")
                                  for s,v in x["splits"].items() if not v["audit"]["passed"]})
                              for x in r if any(not z["audit"]["passed"] for z in x["splits"].values())])
    return out


def data():
    protocol=read(ROOT/"manifest/tasks.json")
    base={i:read(source(i)/"evaluation.json") for i in range(1,101)}
    items={}
    status={}
    grouped={}
    for job in protocol["jobs"]:
        f=task_path(job)
        info=read(f/"status.json")
        status[job["id"]]=info["state"] if info else "pending"
        if not info or info["state"]!="complete":
            continue
        v=read(f/"result.json")
        v["job"]=job
        items[job["id"]]=v
        grouped.setdefault(job["module"],[]).append(v)
    scenarios={}
    for s in read(CONF)["scenarios"]:
        x=[v for v in grouped.get("sensitivity",[]) if v["job"]["tag"]==s]
        scenarios[s]=summarize(x,base,10)
        scenarios[s]["certified_only"]=summarize([r for r in x if r["certified"]],base,10)
        scenarios[s]["numerical_failures"]=[dict(rep=r["job"]["rep"],gate=r["gate"],certified=r["certified"],
              failed_oracles=[k for k,v in r["oracle"].items() if not v["passed"]],terminal=r["terminal"],
              conservative_gap=r["scores"]["conservative_gap"])
              for r in x if not r["gate"] or not r["certified"]]
        if s in ("K2","K3","K5"):
            scenarios[s]["native_partition"]=partition(x,10)
    vbs={}
    vb=grouped.get("vb",[])
    for s,planned in (("default",50),("prior035",10)):
        rows=[v for v in vb if v["job"]["tag"]==s]
        vbs[s]=summarize(rows,base,planned)|dict(coverage=coverage(rows,planned))
        vbs[s]["plug_in"]=summarize([r|dict(metrics=r["plugin"]) for r in rows],base,planned)["metrics"]
        vbs[s]["diagnostics"]={
            "elbo_per_subject":stat([r["diagnostics"]["trace"][-1][1] for r in rows],planned),
            "split_predictive_posterior_mae":stat([r["numerical"]["posterior_predictive"]["independent_half_posterior_mae"] for r in rows],planned),
            "split_predictive_log_difference":stat([r["numerical"]["posterior_predictive"]["independent_half_log_normalizer_diff_per_subject"] for r in rows],planned)}
    dv={r["job"]["rep"]:r for r in vb if r["job"]["tag"]=="default"}
    tv={r["job"]["rep"]:r for r in vb if r["job"]["tag"]=="prior035"}
    ids=sorted(dv.keys()&tv.keys())
    vbs["paired_prior"]={k:stat([tv[i]["recovery"][k]-dv[i]["recovery"][k] for i in ids],10)
                        for k in ("full_relative","pca_relative","beta_rmse","pi_rmse")}
    vbs["paired_prior"]["heldout_ari"]=stat([tv[i]["metrics"]["test"]["ari"]-dv[i]["metrics"]["test"]["ari"] for i in ids],10)
    vbs["paired_prior"]["elbo_per_subject"]=stat([tv[i]["diagnostics"]["trace"][-1][1]-
                                                 dv[i]["diagnostics"]["trace"][-1][1] for i in ids],10)
    for name in ("posterior_covariance_sd","posterior_beta_sd","posterior_pi_sd"):
        vbs["paired_prior"][name]=stat([float(np.mean(tv[i][name])-np.mean(dv[i][name])) for i in ids],10)
    vbs["paired_prior"]["intervals"]={k:{m:stat([t["coverage"][name][level][m]-d["coverage"][name][level][m]
                         for i in ids for t,d in [(tv[i],dv[i])]],10) for m in ("coverage","mean_width")}
                         for k in vbs["default"]["coverage"] for name,level in [k.split("/")]}
    return dict(primary=items.get("analysis"),baseline=summarize(grouped.get("kmeans",[]),base,100),
                vb=vbs,multistart=multistart(grouped.get("multistart",[]),protocol["S5"]),
                sensitivity=scenarios,rank=summarize_rank(grouped.get("rank",[]),protocol["S10"],base),
                costs=costs(items,protocol["jobs"]),states=status,counts=dict(Counter(status.values())))


def table(headers,rows):
    return "\n".join(["| "+" | ".join(headers)+" |","|"+"---|"*len(headers),
                      *("| "+" | ".join(str(x) for x in r)+" |" for r in rows)])


def center(obj):
    return fmt(obj.get("mean"))


def interval(obj):
    limits=obj.get("mean_ci95")
    return f"[{fmt(limits[0])}, {fmt(limits[1])}]" if limits else "—"


def reports(s):
    docs={}
    primary=s["primary"]
    if primary:
        a=primary["all"]
        docs["main_experiment_analysis"]="# 冻结的 100 组主实验\n\n"+table(["方法","训练 ARI","留出 ARI","留出准确率","组别准确率 β / D","Brier","每人对数似然"],[
            [m,fmt(a["classification"]["train"][m]["ari"]["mean"]),fmt(t["ari"]["mean"]),fmt(t["accuracy"]["mean"]),
             fmt(t["fixed"]["mean"])+" / "+fmt(t["covariance"]["mean"]),fmt(t["brier"]["mean"]),fmt(t["log_per_subject"]["mean"])]
            for m,t in a["classification"]["test"].items()])
        docs["main_experiment_analysis"]+="\n\n总体和仅认证统计、偏差、主角、逐类召回、区间及协方差条纹见 [机器可读统计](../tasks/analysis/result.json)。"
        docs["main_experiment_analysis"]+="\n\n"+table(["恢复指标","有效组","均值","MCSE","95% 蒙特卡洛均值区间"],
            [[k,v["n"],center(v),fmt(v.get("mcse")),interval(v)] for k,v in a["recovery"].items()])
        docs["convergence_and_failure_analysis"]="# 主实验终点与失败分析\n\n"+table(
            ["组","失败项","保守参照差 / 门槛","信息下界","得分 / 门槛","留出 ARI","协方差误差","零召回"],
            [[x["rep"],", ".join(x["failures"]),f'{fmt(x["certificate"]["conservative_gap"])} / {fmt(x["local_gap_limit"])}',
              fmt(x["information"]["lower"]),f'{fmt(x["certificate"]["invariant_score"])} / {fmt(x["score_limit"])}',
              fmt(x["test"]["ari"]),fmt(x["covariance_error"]),0 in x["test"]["recall"]]
             for x in primary["failure_cases"]])
        docs["convergence_and_failure_analysis"]+="\n\n终点检验提供局部数值证据。失败项可以重叠。完整轨迹、R-hat、ESS、MCSE 及积分对照均保存在分析记录。"
    for file, heading,key in (("baseline_comparison","K-means 对照","baseline"),("bayesian_extension","变分贝叶斯","vb"),
                             ("prior_sensitivity","先验敏感性","vb"),("multistart_stability","多起点","multistart"),
                             ("sensitivity_analysis","MLE 敏感性","sensitivity"),("rank_oracle_analysis","PCA Oracle 截断秩","rank")):
        block=s[key]
        if file=="prior_sensitivity": block=block["paired_prior"]
        if file=="bayesian_extension": block={k:v for k,v in block.items() if k!="paired_prior"}
        rows=[]
        if key=="rank":
            rows=[[k,v["considered"],fmt(v["scores"]["test"]["ari"].get("mean")),v["scores"]["test"]["ari"]["n"],
                   center(v["paired_ari_vs_rank4"]["test"]),interval(v["paired_ari_vs_rank4"]["test"]),
                   v["parameters"],fmt((v["runtime"] or {}).get("mean"))] for k,v in block.items()]
            header=["秩","可用记录","ARI","通过精度检查的组数","与秩 4 配对差","配对区间","有效参数","平均秒"]
        elif key=="multistart":
            rows=[[rep,len(v["candidates"]),v["winner"],v["ties"],fmt(v["delta"].get("ll")),fmt(v["delta"].get("ari"))] for rep,v in block.items()]
            header=["组","已完成起点","选择的认证起点","近似并列","训练似然差","留出 ARI 差"]
        elif file=="prior_sensitivity":
            rows=[[name,v.get("n"),fmt(v.get("mean")),fmt(v.get("mcse")),v.get("mean_ci95")] for name,v in block.items() if name!="intervals"]
            header=["指标","有效配对","先验差","MCSE","均值区间"]
        else:
            cases={"K-means":block} if key=="baseline" else block
            rows=[[name,v["n"],fmt(v["metrics"]["test"]["ari"]["values"].get("mean")),
                   fmt(v["metrics"]["test"]["ari"]["paired"].get("mean")),fmt(v["metrics"]["test"]["ari"]["paired"].get("mcse")),
                   v["metrics"]["test"]["ari"]["paired"].get("mean_ci95"),fmt(v["recovery"]["full_relative"]["values"].get("mean"))]
                  for name,v in cases.items()]
            header=["场景","完整组","留出 ARI","与 MLE 基准的配对差","MCSE","均值区间","满秩协方差误差"]
        docs[file]=f"# {heading}\n\n"+table(header,rows)+"\n\n[完整统计与有效分母](../summaries/extension-analysis.json)。"
    docs["bayesian_extension"]+="\n\n条件后验核验固定全局参数。留出预测对变分全局因子及新个体标准正态随机效应积分。变分后验均值协方差为 E_q[AAᵀ]。覆盖率以重复为单位，单列满秩真值与 PCA 目标。"
    vb=s["vb"]["default"]
    docs["bayesian_extension"]+="\n\n"+table(["留出指标","变分预测均值","全局位置 plug-in 均值","与 MLE 配对差","配对区间"],
        [[k,center(vb["metrics"]["test"][k]["values"]),center(vb["plug_in"]["test"][k]["values"]),
          center(vb["metrics"]["test"][k]["paired"]),interval(vb["metrics"]["test"][k]["paired"])] for k in CORE])
    docs["bayesian_extension"]+="\n\n"+table(["目标 / 名义水平","实际覆盖率","平均宽度"],
        [[k,center(v["coverage"]),center(v["mean_width"])] for k,v in vb["coverage"].items()])
    docs["bayesian_extension"]+="\n\n"+table(["变分计算诊断","组数","均值","MCSE"],
        [[k,v["n"],center(v),fmt(v.get("mcse"))] for k,v in vb["diagnostics"].items()])
    docs["baseline_comparison"]+="\n\nK-means 使用训练轨迹，训练标签仅用于事后对齐。Huang、Li 与 Guan 对广义纵向轨迹的比较提供研究背景。这里的传统基准按冻结协议对原始响应向量聚类。独立 Logistic Mixture 为可选比较，现有正式代码未包含这一基准，本次以预先要求的 K-means 为传统对照。 [Huang、Li 与 Guan](https://doi.org/10.1080/01621459.2014.957286)。"
    docs["sensitivity_analysis"]+="\n\nK 错设以原始列联表和分区 ARI 评价。不同响应族或访视数的绝对对数似然没有作跨场景差值。计数模型共享预定尺度校准，完整分布与数值预检见各任务记录。"
    docs["sensitivity_analysis"]+="\n\n"+table(["场景","认证 / 完整","固定效应组配对差","协方差组配对差","满秩协方差误差配对差","PCA Oracle − MLE ARI"],
        [[k,f'{v["certified"]["count"]} / {v["n"]}',center(v["metrics"]["test"]["fixed"]["paired"]),
          center(v["metrics"]["test"]["covariance"]["paired"]),center(v["recovery"]["full_relative"]["paired"]),center(v["fit_gap"])]
         for k,v in s["sensitivity"].items()])
    docs["sensitivity_analysis"]+="\n\n"+table(["拟合 K","固定效应分区 ARI","协方差分区 ARI","最常见的共分组类别对","存在空 MAP 类别"],
        [[k,center(v["fixed_partition_ari"]),center(v["covariance_partition_ari"]),
          max(v["class_pair_shared_component"],key=lambda c:v["class_pair_shared_component"][c].get("mean",-1))
              if v["assignments"] else "—",v["empty_fitted_component_cases"]["count"]]
         for k in ("K2","K3","K5") for v in [s["sensitivity"][k]["native_partition"]]])
    failed_counts=[(m,r) for m in ("poisson","nb") for r in s["sensitivity"][m]["numerical_failures"]]
    if failed_counts:
        docs["sensitivity_analysis"]+="\n\n"+table(["响应","组","是否认证","未通过精度的 Oracle","终点参照差","停止项"],
           [[m,r["rep"],r["certified"],", ".join(r["failed_oracles"]),fmt(r["conservative_gap"]),
              f'{r["terminal"]["px"]} / {r["terminal"]["newton"]}'] for m,r in failed_counts])
    docs["rank_oracle_analysis"]+="\n\n四阶和十阶直接复用。预算内未达到原积分精度的结果标在相应记录中，主要汇总仅使用精度通过的记录。"
    docs["computational_cost"]="# 计算成本\n\n"+table(["模块","完整组","每组墙钟时间中位数（秒）","最慢（秒）","每组峰值内存中位数（GiB）"],
        [[k,v["wall_seconds"]["n"],fmt(v["wall_seconds"].get("median")),fmt(v["wall_seconds"].get("max")),
          fmt(v["peak_gib"].get("median"))] for k,v in s["costs"].items()])
    docs["computational_cost"]+="\n\n时间含该任务的认证和必要 Oracle 计算；分阶段时间见统计 JSON。服务器 CPU、内存和并发记录见 [资源使用](../monitor/resource_usage.csv)。"
    docs["course_requirement_checklist"]="# 课程要求证据清单\n\n"+table(["证据","状态"],[
        ["概率模型、PCA 与 likelihood","冻结代码、设计与既有理论"],["初始化和收敛","主实验和新增多起点记录"],
        ["Zeger 与 Karim (1991)","既有理论。借用 GLMM 条件分布与 Gibbs/MH 思路，正式 MLE 的采样针对潜变量。"],
        ["McCulloch (1997)","既有理论和主实验。MCEM 后的联合精修使用数值积分的观测似然。"],
        ["Booth 与 Hobert (1999)","既有理论与终点诊断。自适应精度、Student-t 提议及独立核验。"],
        ["Bayesian VB 与先验","按正式输出有效分母，并区分固定全局参数核验与全局后验校准。"],
        ["敏感性场景","各场景见正式记录与分母"],["额外时间相关、非高斯随机效应、全局 MCMC","局限性，未做新增评估"]])
    docs["final_executive_summary"]="# 项目补充实验\n\n"+table(["终态","任务数"],s["counts"].items())
    if primary:
        a=primary["all"]
        c=primary["certification"]
        docs["final_executive_summary"]+=(f"\n\n冻结的主实验有 {c['count']}/{c['n']} 组通过局部数值认证。"
            f"全部 MLE 的平均留出 ARI 为 {center(a['classification']['test']['mle']['ari'])}，"
            f"平均满秩协方差相对误差为 {center(a['recovery']['full_relative'])}。"
            f"K-means 的配对留出 ARI 差为 {center(s['baseline']['metrics']['test']['ari']['paired'])}。"
            f"Full Oracle 与 rank-4 PCA Oracle 的平均配对差为 {center(a['paired_gaps']['test']['full-pca'])}，"
            f"PCA Oracle 与 MLE 的配对差为 {center(a['paired_gaps']['test']['pca-mle'])}。")
    mp=vb["metrics"]["test"]["ari"]
    docs["final_executive_summary"]+=(f"\n\n默认 VB 留出 ARI 的均值为 {center(mp['values'])}，配对差区间为 {interval(mp['paired'])}。"
        "先验比较涉及 10 组预先指定数据，覆盖率受低秩模型错设和变分近似共同影响。"
        f"\n\n两个计数族各保留一次完整预检。由于数值可靠性不足，后续计数任务依据门槛暂停，共 {s['counts'].get('blocked',0)} 项标记为阻塞。"
        "\n\n"+" · ".join(f"[{k}]({k}.md)" for k in docs if k!="final_executive_summary"))
    for k,txt in docs.items():
        (ROOT/"reports"/f"{k}.md").write_text(txt+"\n")


def figures(s):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    scenarios=list(s["sensitivity"])
    x=np.arange(len(scenarios))
    fig, axes=plt.subplots(2,2,figsize=(12,7),layout="constrained")
    for j,(key,ax) in enumerate(zip(("ari","covariance"),axes[0])):
        vals=[s["sensitivity"][a]["metrics"]["test"][key]["paired"] for a in scenarios]
        ax.bar(x,[v.get("mean",0) for v in vals],color=["#325987" if v["n"] else "#dedede" for v in vals])
        ax.set(xticks=x,xticklabels=scenarios,title=f"Paired held-out difference · {key}")
        ax.tick_params(axis="x",rotation=45)
        ax.axhline(0,color=".3",lw=.7)
    r=list(s["rank"].values())
    axes[1,0].plot((2,4,6,8,10),[v["scores"]["test"]["ari"].get("mean",np.nan) for v in r],"o-")
    axes[1,0].set(xlabel="Oracle rank",ylabel="Held-out ARI")
    axes[1,1].plot((2,4,6,8,10),[v["parameters"] for v in r],"o-")
    axes[1,1].set(xlabel="Rank",ylabel="Effective parameters (K=4)")
    for ext in ("pdf","png"): fig.savefig(ROOT/"beamer-ready"/f"extension-overview.{ext}",dpi=150)
    plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(12,3.7),layout="constrained")
    ranks=(2,4,6,8,10)
    for group,k in zip(("A","B"),range(2)):
        axes[0].plot(ranks,[v["explained"][k] for v in r],"o-",label=group)
    axes[0].legend(title="Covariance")
    axes[0].set(xlabel="Rank",ylabel="Variance explained")
    axes[1].plot(ranks,[v["scores"]["test"]["ari"].get("mean",np.nan) for v in r],"o-")
    axes[1].set(xlabel="Rank",ylabel="Held-out ARI")
    axes[2].plot(ranks,[v["runtime"].get("mean",np.nan) for v in r],"o-")
    axes[2].set(xlabel="Rank",ylabel="Mean elapsed seconds")
    for ext in ("pdf","png"): fig.savefig(ROOT/"beamer-ready"/f"oracle-rank.{ext}",dpi=150)
    plt.close(fig)
    rows=[(g,t["n"],t["metrics"]["test"]["ari"]["values"].get("mean"),
            t["metrics"]["test"]["ari"]["paired"].get("mean")) for g,t in s["sensitivity"].items()]
    with (ROOT/"beamer-ready"/"sensitivity.csv").open("w") as f:
        out=csv.writer(f); out.writerow(("scenario","n","mean_ari","paired_difference")); out.writerows(rows)
    ending=" "+chr(92)*2
    lines=[r"\begin{tabular}{lrrr}",r"\toprule","Scenario & Valid fits & Test ARI & Paired difference"+ending,r"\midrule"]
    lines.extend(" & ".join([g,str(n),fmt(a),fmt(b)])+ending for g,n,a,b in rows)
    lines.extend([r"\bottomrule",r"\end{tabular}"])
    (ROOT/"beamer-ready"/"sensitivity.tex").write_text("\n".join(lines)+"\n")
    if s["primary"]:
        data=s["primary"]["all"]["classification"]
        traces=[[m,fmt(data["train"][m]["ari"]["mean"]),fmt(data["test"][m]["ari"]["mean"]),
                 fmt(data["test"][m]["ari"]["mcse"]),fmt(data["test"][m]["brier"]["mean"])] for m in data["test"]]
        tex=[r"\begin{tabular}{lrrrr}",r"\toprule","Method & Train ARI & Test ARI & MCSE & Brier"+ending,r"\midrule"]
        tex.extend(" & ".join(row)+ending for row in traces)
        tex.extend([r"\bottomrule",r"\end{tabular}"])
        (ROOT/"beamer-ready"/"primary-classification.tex").write_text("\n".join(tex)+"\n")
    (ROOT/"beamer-ready"/"README.md").write_text("Primary figures reside in tasks/analysis/figures. Extension figure and tables use summaries/extension-analysis.json. Suggested order is DGP, primary, baseline, VB, multi-start, sensitivity, rank, limitations.\n")


def main():
    s=data()
    if "--verify" in sys.argv:
        write(ROOT/"summaries/local-rebuild.json",s)
        return
    write(ROOT/"summaries/extension-analysis.json",s)
    reports(s)
    figures(s)


if __name__=="__main__":
    main()
