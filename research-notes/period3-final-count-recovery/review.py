"""Build a portable, self-contained review from the immutable case archives."""
from collections import Counter
import csv
from functools import lru_cache
import json
from pathlib import Path
import shutil
import sys

import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"period3-final-extension"))
from common import ROOT as EXT, read, source, write
from report import stat, table, fmt, interval
from diagnose import OUT, certificate_values

PACKAGE=OUT/"review-package"
METRICS=("ari","accuracy","fixed","covariance","brier","classification_log_score","log_per_subject","entropy")
NO=["N/A"]*6


def st(values,n):
    a=stat(values,n)
    return [a["n"],*(fmt(a.get(k)) for k in ("mean","sd","mcse","median")),interval(a)] if a["n"] else NO


def report_metric(name, values, planned):
    return [name,*st(values,planned)]


def logscore(prob, truth):
    return float(-np.log(prob[np.arange(len(truth)),truth].clip(1e-300)).mean())


@lru_cache
def primary(rep):
    return read(source(rep)/"evaluation.json")


def archived_scores(rep):
    row=primary(rep)
    with np.load(source(rep)/"predictions.npz") as data:
        out={}
        for split in ("train","test"):
            y=data[f"{split}_y"]
            out[split]={}
            for m in ("mle","pca","full","marginal","latent"):
                if m in ("full","pca") and not row["oracle_precision"][split][m]:
                    continue
                if m=="latent":
                    out[split][m]=row["latent"][split]|{"classification_log_score":logscore(data[f"{split}_latent"],y%2)}
                else:
                    out[split][m]=row["assessment"][split][m]|{"classification_log_score":logscore(data[f"{split}_{m}"],y)}
        return out


def csvfile(name, headers, rows):
    with (PACKAGE/name).open("w") as f:
        writer=csv.writer(f)
        writer.writerow(headers)
        writer.writerows(rows)


def matrix(x):
    return "\n".join(" ".join(f"{v: .5f}" for v in r) for r in x)


def fit_failure(rep, name, start, a, metrics, error):
    v=certificate_values(a)
    n=200 if name=="n200" else 800 if name=="n800" else 400
    cfg=read(Path("configs/endpoint_certificate.json"))
    def values(k):
        if k=="independent_likelihood":
            e,b=v["endpoint"],v["reference"]
            return f"endpoint GH/RQMC {e['her_movement']:.4g}/{e['rq_discrepancy']:.4g}, ref {b['her_movement']:.4g}/{b['rq_discrepancy']:.4g}, info-vs-GH {v['info_ll_gap']:.4g}", "GH ≤ 0.15, RQMC ≤ 0.75, info ≤ 0.15"
        if k=="identifiable_score":
            return f"invariant {v['score']:.5g}, horizontal {v['horizontal']:.5g}", "both < 0.005"
        if k=="interior":
            return f"π min {v['min_pi']:.5g}, loading σ min {v['min_loading_sv']:.5g}", "π > 0.002, σ > 1e-6"
        if k=="observed_information":
            return f"{v['info_lower']:.6g}", "> 0"
        if k=="deterministic_px":
            m=v["px_moves"]
            return (f"moves β/π/D {m['beta']:.4g}/{m['pi']:.4g}/{m['covariance']:.4g}, "
                    f"map disagreement {max(v['px_difference'][x] for x in m):.4g}, "
                    f"Q {min(v['px_q']):.4g} to {max(v['px_q']):.4g}, M residual {v['px_residual']:.4g}, "
                    f"gain upper {v['px_gain_upper']:.4g}, integral {v['px_integral']['reliable']}"), (
                    f"moves < 0.015, disagreement ≤ {cfg['map_agreement_fraction']*.015:g}, Q in [−0.015, {n*.005:g}], "
                    f"M ≤ 2e-6, gain upper ≤ {n*.005:g}, reliable integral")
        if k=="independent_chains":
            q=v["chains_full"]["q"]
            t=v["chains_subject"]["rows"]
            subject_bad=sum(x["rhat"] is None or x["rhat"]>1.01 or x["ess"] is None or x["ess"]<400 for x in t.values())
            return (f"Q R̂ {fmt(q['rhat'])}, ESS {fmt(q['ess'])}, MCSE {fmt(q['mcse'])}, "
                    f"Q disagreement {abs(q['mean']-v['chains_full']['reference']):.4g}, subject failures {subject_bad}/{len(t)}"), (
                    f"R̂ ≤ 1.01, ESS ≥ 400, MCSE ≤ {n*.0005:g}, Q diff ≤ max({n*.0005:g}, 3 MCSE), all subject tests pass")
        if k=="local_reference":
            return f"gap {v['gap']:.5g}, reference score {v['reference']['score']:.5g}", f"gap ≤ {n*.005:g}, reference score < 0.005"
        return "independent accepted-move audit failed", "all moves independently pass"
    return [[rep,name,start,k,*values(k),fmt(metrics["ari"]),fmt(error)]
            for k,ok in v["criteria"].items() if not ok]


def g_class(c):
    counts=np.array(c)
    rows=np.maximum(counts.sum(1),1)
    groups=counts.argmax(1)
    map_groups={}
    for k in range(counts.shape[1]):
        map_groups[str(k+1)]=",".join(str(i+1) for i in np.flatnonzero(groups==k)) or "—"
    split=[str(i+1) for i in range(4) if counts[i].sum() and (counts[i]>=.2*rows[i]).sum()>1]
    return "/".join(f"{k}:{v}" for k,v in map_groups.items()), ",".join(split) or "—"


def run():
    findings=read(EXT/"summaries/local-rebuild.json")
    manifest=read(EXT/"manifest/tasks.json")
    archive=read(EXT/"tasks/analysis/result.json")
    cases={}
    for j in manifest["jobs"]:
        folder=EXT/"tasks"/j["id"]
        status=read(folder/"status.json")
        if status["state"]=="complete" and j["module"]!="analysis":
            cases[j["id"]]=read(folder/"result.json")|{"job":j,"runtime_task":status["seconds"]}
    by={k:[v for v in cases.values() if v["job"]["module"]==k] for k in ("sensitivity","kmeans","vb","multistart","rank")}
    S10=manifest["S10"]
    indexed={i:archived_scores(i) for i in range(1,101)}
    km={v["job"]["rep"]:v["metrics"] for v in by["kmeans"]}
    parts=["# Period-3 项目研究材料","本文件内嵌关键结果和原始诊断数值，可单独上传审阅。"]
    def add(*x): parts.extend(x)
    def section(name): add("## "+name)
    header=["指标","有效数","均值","SD","MCSE","中位数","95% MC 区间"]
    section("概率模型、研究范围与统计口径")
    add("训练 n=400，独立留出 n=120，T=50，K=4，p=12，q=10，估计 r=4，真实随机效应协方差满秩。Bernoulli logistic 潜变量模型采用 Fourier 设计，类别 1/2 共用 βA，3/4 共用 βB，类别 1/3 共用 D_A，2/4 共用 D_B，π 均为 1/4。q=10 系数坐标的 Toeplitz 真值使用 ρ=0.9，σ²=3.94142136/10，D_A 的距离 h 对应 σ²ρ^h cos(2πh/3)，D_B 对应 σ²ρ^h。协方差约束仅为各类 A Aᵀ，r=4。估计采用数据驱动起点、Adaptive PX-MCEM、独立保护的联合观测似然 Newton 及固定端点认证。分类使用 MAP，估计标签只在训练集事后对齐。")
    add("区间使用重复层面的 t Monte Carlo 区间，二项认证区间使用 Wilson。删去未达积分门槛的 Oracle 指标，保留所有可计算 MLE，再分别报告认证子集。负分类对数分数越低越好，每人联合观测 log likelihood 越高越好。边际乘积为独立性参照。随机效应 Oracle 只用于二分类协方差组。K-means 无概率分数或参数恢复。Independent Logistic Mixture 为可选基准，本轮未运行。")
    add("完整观测似然是 ∑ᵢ log Σₖ πₖ∫p(yᵢ|k,u)φᵣ(u)du。Gibbs 更新类别，条件及联合 Student-t MH 更新分量与得分，E-step 用 Rao–Blackwell 概率。PX 用辅助 Ψ 的加权二阶矩更新，经 A←A chol(Ψ) 回到原模型。联合精修使用可识别坐标中的 Fisher 得分、Louis 信息与独立似然接受保护。端点认证要求似然一致、可识别得分及信息、固定 PX 映射、独立链及局部数值参照同时通过。")
    add("原选择随机排列的 S5 = "+str(manifest["S5"])+"。S10 = "+str(S10)+"。默认 VB S50 = "+str(manifest["S50"])+"。")
    section("100 组主要分类结果")
    main_rows=[]
    for split in ("train","test"):
        for m in ("mle","kmeans","pca","full","marginal","latent"):
            vectors={i:(km[i][split] if m=="kmeans" else indexed[i][split].get(m,{})) for i in range(1,101)}
            for k in (*METRICS,"covariance_ari"):
                if m=="latent" and k not in ("covariance","covariance_ari","brier","classification_log_score","entropy"):
                    continue
                main_rows.append(report_metric(f"{split} / {m} / {k}",[r.get(k) for r in vectors.values()],100))
    add(table(header,main_rows))
    csvfile("main-statistics.csv",header,main_rows)
    main=archive["all"]
    add(table(["划分","方法","四类混淆矩阵","每类平均召回","出现零召回"],[
        [s,m,str(v["confusion"]),str([a.get("mean") for a in v["recall"]]),str(main["zero_recall"][s][m])]
        for s in ("train","test") for m,v in main["classification"][s].items()]))
    add(table(header,[report_metric(f"{split} / {gap}",[
        indexed[i][split][a]["ari"]-indexed[i][split][b]["ari"] for i in range(1,101)
        if a in indexed[i][split] and b in indexed[i][split]],100)
         for split in ("train","test") for gap,a,b in [("full − PCA","full","pca"),("PCA − MLE","pca","mle")]]))
    add(table(header,[report_metric(f"{s}: K-means − MLE ARI",
            [km[i][s]["ari"]-indexed[i][s]["mle"]["ari"] for i in range(1,101)],100) for s in ("train","test")]))
    section("真值、谱截断与协方差恢复")
    design=read(EXT/"tasks/analysis/truth/design.json")
    D=np.array(design["D"])[[0,1,0,1]]; Dt=np.array(design["target_D"])[[0,1,0,1]]
    add("理论 rank-4 截断相对 Frobenius 误差（类别 1–4）为 "+str((np.linalg.norm(D-Dt,axis=(1,2))/np.linalg.norm(D,axis=(1,2))).tolist())+
        "。真值 β 为 "+str(design["truth"]["beta"])+"。100 组 β 逐坐标偏差为 "+str(main["beta_bias"])+"。π 逐类别偏差为 "+str(main["pi_bias"])+"。")
    add(table(header,[[k,v["n"],*(fmt(v.get(f)) for f in ("mean","sd","mcse","median")),interval(v)]
                      for k,v in main["recovery"].items()]))
    all_D=np.array([read(source(i)/"fit.json")["aligned"]["A"] for i in range(1,101)])
    all_D=all_D @ all_D.swapaxes(-1,-2)
    for k in range(4):
        add(f"### 类别 {k+1} 协方差（10×10）")
        for label,x in (("满秩真值",D[k]),("rank-4 目标",Dt[k]),("标签对齐后平均估计",all_D[:,k].mean(0)),("逐元素跨重复 SD",all_D[:,k].std(0,ddof=1))):
            add(label+"\n\n    "+matrix(x).replace("\n","\n    "))
        add(table(header,[[f"主角 {j+1}（度）",v["n"],*(fmt(v.get(f)) for f in ("mean","sd","mcse","median")),interval(v)]
                    for j,v in enumerate(main["principal_angles"][str(k+1)])]))
        add(table(["h","真实副对角均值","偏差","SD","5%","50%","95%"],
             [[h,*[fmt(x) for x in (main["subdiagonal"]["truth"][k][h],main["subdiagonal"]["bias"][k][h],
                 main["subdiagonal"]["sd"][k][h],*(q[k][h] for q in main["lag_q05_q50_q95"]))]] for h in range(10)]))
    section("终点认证、未认证逐项诊断与计算成本")
    exceptions=[]
    for i in range(1,101):
        a=read(source(i)/"fit.json")
        if not a["certificate"]["certified"]:
            exceptions += fit_failure(i,"冻结主实验",0,a,indexed[i]["test"]["mle"],a["parameters"]["full_relative"])
    new=[*by["sensitivity"],*by["multistart"]]
    for x in new:
        if not x["certified"]:
            j=x["job"]
            a=read(EXT/"tasks"/j["id"]/"certificate.json")
            exceptions+=fit_failure(j["rep"],j["tag"] if j["module"]=="sensitivity" else "Multi-start",
                              j["tag"] if j["module"]=="multistart" else 0,a,x["metrics"]["test"],x["covariance"].get("full_relative"))
    exc_head=["数据 ID","场景","起点","失败判据","实测值","阈值","留出 ARI","满秩协方差误差"]
    add("主实验 92/100 认证。新增 107/122 认证，15 个未认证包含两个计数预检。下表每行对应一项失败判据。多起点的同一数据 ID 可出现多次。",table(exc_head,exceptions))
    csvfile("uncertified-criteria.csv",exc_head,exceptions)
    group_rows=[]
    for label, rows in [("主实验/认证",[i for i in range(1,101) if read(source(i)/"fit.json")["certificate"]["certified"]]),
                        ("主实验/未认证",[i for i in range(1,101) if not read(source(i)/"fit.json")["certificate"]["certified"]])]:
        group_rows.append(report_metric(label+" ARI",[indexed[i]["test"]["mle"]["ari"] for i in rows],len(rows)))
        group_rows.append(report_metric(label+" D",[primary(i)["recovery"]["full_relative"] for i in rows],len(rows)))
    for b in (True,False):
        for group in ("sensitivity","multistart"):
            rows=[x for x in by[group] if x["certified"]==b]
            for m,values in (("ARI",[x["metrics"]["test"]["ari"] for x in rows]),("D",[x["covariance"].get("full_relative") for x in rows])):
                group_rows.append(report_metric(f"{group} / 认证={b} / {m}",values,len(rows)))
    add(table(header,group_rows))
    cert_s=sum(x["certified"] for x in by["sensitivity"])
    cert_m=sum(x["certified"] for x in by["multistart"])
    add("331 项为 120 个敏感性、20 个额外起点、60 个 VB、100 个 K-means、30 个新增 Oracle 秩积分和 1 个主实验归档分析。313 项完成，18 项按原预检停派（每个计数族 9 项）。102 次敏感性加 20 次多起点构成 122 次新增 MLE。"+
        f"认证分别为 {cert_s}/102 和 {cert_m}/20。")
    cost=[]
    for name,v in findings["costs"].items():
        a,b=v["wall_seconds"],v["peak_gib"]
        cost.append([name,a["n"],fmt(a.get("mean")),fmt(a.get("median")),fmt(a.get("quantiles",{}).get("0.05")),
                      fmt(a.get("quantiles",{}).get("0.95")),fmt(b.get("median")),fmt(b.get("max"))])
    add(table(["模块","有效组","平均秒","中位秒","P05 秒","P95 秒","峰值内存中位 GiB","峰值内存最大 GiB"],cost))
    with (EXT/"monitor/resource_usage.csv").open() as f:
        cpu=np.array([float(row["cpu_percent"]) for row in csv.DictReader(f) if int(row["workers"])>0])
    add(f"12 vCPU，单线程 worker，受采样阶段与调度影响，活动期 CPU 采样均值 {cpu.mean():.2f}%，中位 {np.median(cpu):.2f}%。"
        "MLE 墙钟含初始化、独立终点认证和必要 Oracle 积分。VB 含训练和预测积分，未执行等价的 MLE 认证；运行时间不具有等终点口径。")
    section("敏感性与配对差异")
    groups={name:[v for v in by["sensitivity"] if v["job"]["tag"]==name] for name in findings["sensitivity"]}
    summary=[]
    summary.append(["同种子 S10",10,*[fmt(np.mean(v)) for v in [
        [indexed[i]["test"]["mle"]["ari"] for i in S10],[indexed[i]["test"]["pca"]["ari"] for i in S10],
        [indexed[i]["test"]["full"]["ari"] for i in S10],[indexed[i]["test"]["mle"]["fixed"] for i in S10],
        [indexed[i]["test"]["mle"]["covariance"] for i in S10],[primary(i)["recovery"]["beta_rmse"] for i in S10],
        [primary(i)["recovery"]["full_relative"] for i in S10]]],
        str(sum(read(source(i)/"fit.json")["certificate"]["certified"] for i in S10))+"/10",
        fmt(np.mean([read(source(i)/"fit.json")["profile"]["wall_seconds"] for i in S10]))])
    for name,rows in groups.items():
        def mid_oracle(key):
            x=[v["oracle"][key]["metrics"]["ari"] for v in rows if v["oracle"][key]["passed"]]
            return f"{fmt(np.mean(x))} ({len(x)})" if x else "N/A"
        f=findings["sensitivity"][name]
        test=f["metrics"]["test"]
        summary.append([name,len(rows),fmt(test["ari"]["values"].get("mean")),mid_oracle("test_pca"),mid_oracle("test_full"),
            fmt(test["fixed"]["values"].get("mean")),fmt(test["covariance"]["values"].get("mean")),
            fmt(f["recovery"]["beta_rmse"]["values"].get("mean")),fmt(f["recovery"]["full_relative"]["values"].get("mean")),
            f'{f["certified"]["count"]}/{len(rows)}',fmt(np.mean([x["runtime_task"] for x in rows]))])
    heads=["场景","R","MLE 留出 ARI","PCA Oracle ARI（n）","Full Oracle ARI（n）","固定效应准确率","协方差准确率","β RMSE","D 误差","认证","平均秒"]
    add(table(heads,summary))
    csvfile("sensitivity-scenarios.csv",heads,summary)
    pair_rows=[]
    for name,f in findings["sensitivity"].items():
        for split in ("train","test"):
            for k,v in f["metrics"][split].items():
                x=v["paired"]
                if x["n"]:
                    pair_rows.append([f"{name} / {split} / {k}",x["n"],*(fmt(x.get(a)) for a in ("mean","sd","mcse","median")),interval(x)])
        for k,v in f["recovery"].items():
            x=v["paired"]
            if x["n"]:
                pair_rows.append([f"{name} / recovery / {k}",x["n"],*(fmt(x.get(a)) for a in ("mean","sd","mcse","median")),interval(x)])
    add("每个差值用同一 ID 的冻结 Bernoulli MLE。不同响应或访视方案的联合对数似然不作差。错设 K 用原生分区。原计数行仅为各 1 组失败预检，不代表场景总体。",table(header,pair_rows))
    csvfile("sensitivity-paired.csv",header,pair_rows)
    section("K 错设逐组原生分区")
    add("列联表行是真实类别，列是拟合类别原编号。末两列给出按每个真实类别中最大归属计数推得的合并，以及至少有两个拟合类别各占真实类别 20% 的描述性分裂。")
    kh=["K","ID","Joint ARI","固定分区 ARI","协方差分区 ARI","列联表","π","最终 LL","认证","按主要去向合并","分裂"]
    kr=[]
    for name in ("K2","K3","K5"):
        for v in groups[name]:
            t=v["metrics"]["test"]
            kr.append([name,v["job"]["rep"],fmt(t["ari"]),fmt(t["fixed_partition_ari"]),fmt(t["covariance_partition_ari"]),
                str(t["confusion_native"]),str([round(x,4) for x in v["aligned"]["pi"]]),fmt(v["ll"]),v["certified"],*g_class(t["confusion_native"])])
    add(table(kh,kr))
    csvfile("k-sensitivity-per-replication.csv",kh,kr)
    add("K=2 的 10 组中，每组主要归属都与固定效应分组一致。K=3 在 5 组主要合并类别 1/2，另外 5 组主要合并 3/4，部分真实类别亦发生分裂。K=5 中可见新成分分担某个真实类别，也出现把两个真实类别主要归到同一成分的情形。")
    section("五数据集、每组五个起点")
    h=["ID","起点","训练 LL","高精度积分范围宽度","认证","留出 ARI","D 误差","墙钟秒"]
    rows=[]
    for i,v in findings["multistart"].items():
        for x in v["candidates"]:
            rows.append([i,x["start"],fmt(x["ll"]),fmt(np.ptp(x["values"])),x["passed"],fmt(x["ari"]),fmt(x["covariance"]),fmt(x["seconds"])])
    add(table(h,rows))
    csvfile("multi-start.csv",h,rows)
    add(table(["ID","选择","近似并列","训练 LL 差","ARI 差","D 误差差","协方差解矩阵距离"],
         [[i,v["winner"],v["ties"],fmt(v["delta"].get("ll")),fmt(v["delta"].get("ari")),fmt(v["delta"].get("covariance")),
           fmt(v["aligned_distances"].get("0",{}).get("covariance"))] for i,v in findings["multistart"].items()]))
    add("74、8、2 有超出积分差异的训练似然改善，该三组的 ARI 和协方差误差也同时改善。独立成功案例来自五个数据集，统计单位不包括同数据的其他起点。")
    section("变分贝叶斯、两种先验和可解释的误差分解")
    vb=findings["vb"]
    for tag in ("default","prior035"):
        group=vb[tag]
        add("### "+tag,table(["指标","预测均值","配对差均值","SD","MCSE","配对区间","n"],
            [[f"{s}/{k}",fmt(d["values"].get("mean")),fmt(d["paired"].get("mean")),fmt(d["paired"].get("sd")),
            fmt(d["paired"].get("mcse")),interval(d["paired"]),d["paired"]["n"]]
            for s in ("train","test") for k,d in group["metrics"][s].items() if d["values"]["n"]]+
            [[k,fmt(d["values"].get("mean")),fmt(d["paired"].get("mean")),fmt(d["paired"].get("sd")),
            fmt(d["paired"].get("mcse")),interval(d["paired"]),d["paired"]["n"]] for k,d in group["recovery"].items() if d["values"]["n"]]))
        add(table(["覆盖目标 / 水平","覆盖率","宽度","类 1–4 覆盖率","对角 / 非对角覆盖率"],
              [[k,fmt(v["coverage"].get("mean")),fmt(v["mean_width"].get("mean")),
               " / ".join(fmt(c["coverage"].get("mean")) for c in v["classes"].values()),
               " / ".join(fmt(v.get(c,{}).get("coverage",{}).get("mean")) for c in ("diagonal","off_diagonal"))]
                for k,v in group["coverage"].items()]))
    vr={tag:{v["job"]["rep"]:v for v in by["vb"] if v["job"]["tag"]==tag} for tag in ("default","prior035")}
    rows=[]
    for i,x in vr["default"].items():
        t=x["metrics"]["test"]
        diag=x["diagnostics"]
        rows.append([i,x["job"]["tag"],fmt(indexed[i]["test"]["mle"]["ari"]),fmt(t["ari"]),fmt(x["plugin"]["test"]["ari"]),
                     fmt(t["fixed"]),fmt(t["covariance"]),fmt(t["brier"]),fmt(t["classification_log_score"]),
                     *[fmt(x["recovery"][k]) for k in ("beta_rmse","pi_rmse","full_relative","pca_relative")],
                     fmt(diag["trace"][0][1]),fmt(diag["trace"][-1][1]),fmt(x["runtime"])])
    vh=["ID","先验","MLE ARI","VB ARI","plug-in ARI","β组准确率","D组准确率","Brier","分类 log score","β RMSE","π RMSE","D error","PCA error","起始 ELBO","结束 ELBO","秒"]
    add(table(vh,rows))
    csvfile("vb-per-replication.csv",vh,rows+[[i,x["job"]["tag"],fmt(indexed[i]["test"]["mle"]["ari"]),fmt(x["metrics"]["test"]["ari"]),
       fmt(x["plugin"]["test"]["ari"]),*[fmt(x["metrics"]["test"][k]) for k in ("fixed","covariance","brier","classification_log_score")],
       *[fmt(x["recovery"][k]) for k in ("beta_rmse","pi_rmse","full_relative","pca_relative")],
       fmt(x["diagnostics"]["trace"][0][1]),fmt(x["diagnostics"]["trace"][-1][1]),fmt(x["runtime"])] for i,x in vr["prior035"].items()])
    quantities={k:(lambda r,k=k:r["metrics"]["test"][k]) for k in METRICS}
    quantities.update({k:(lambda r,k=k:r["recovery"][k]) for k in ("beta_rmse","pi_rmse","full_relative","pca_relative")})
    add("以下为 s_A=0.35 减 s_A=0.65 的同 10 组配对差。",table(header,[
        report_metric(k,[fn(vr["prior035"][i])-fn(vr["default"][i]) for i in S10],10) for k,fn in quantities.items()]))
    add(table(["ID","ARI 0.65 / 0.35","D error 0.65 / 0.35","Brier 0.65 / 0.35","ELBO 0.65 / 0.35"],[
        [i,*[" / ".join(fmt(fn(vr[t][i])) for t in ("default","prior035")) for fn in
           [quantities["ari"],quantities["full_relative"],quantities["brier"],lambda r:r["diagnostics"]["trace"][-1][1]]]] for i in S10]))
    add(table(header,[report_metric("集成减 plug-in / "+k,[
              x["metrics"]["test"][k]-x["plugin"]["test"][k] for x in vr["default"].values()],50) for k in METRICS]))
    add(table(header,[report_metric("独立全局半样本预测差 / "+k,
          [x["numerical"]["posterior_predictive"][k] for x in vr["default"].values()],50)
          for k in ("independent_half_posterior_mae","independent_half_log_normalizer_diff_per_subject")]))
    pilot=[x for x in vr["default"].values() if x["numerical"].get("conditional_fixed_global")]
    late=[x["diagnostics"]["trace"] for x in vr["default"].values()]
    add(table(header,[report_metric("终末 ELBO 减起始",[x[-1][1]-x[0][1] for x in late],50),
       report_metric("终末记录减前一记录",[x[-1][1]-x[-2][1] for x in late],50),
       *[report_metric("固定全局条件诊断 / "+k,[x["numerical"]["conditional_fixed_global"][k] for x in pilot],len(pilot))
         for k in pilot[0]["numerical"]["conditional_fixed_global"]]]))
    add("两种先验的 ELBO 对应不同目标。全局 Helmert logit 坐标为 N(0,I)，固定效应系数为 N(0,1.25²)，载荷为 N(0,s_A²)。局部得分与全局参数使用高斯变分因素，条件类别概率解析计算。后验均值采用 E_q[AAᵀ]，预测先对各变分全局抽样计算联合质量再归一化。固定全局条件核验只检验局部近似。建议在 S5 冻结 VB 终点上先把 32 个全局样本提高到 128 且保留两个独立子批，再比较固定全局局部变分与精确矩。以现有预测成本线性外推，预计约每组 15–60 秒单核，须用第一组实测。确定全局近似与优化对恢复损失的贡献仍需要额外验证。")
    section("PCA Oracle 秩敏感性")
    rank_rows=[]
    for rank,v in findings["rank"].items():
        for split in ("train","test"):
            d=v["scores"][split]
            for name in ("ari","brier","log_per_subject"):
                x=d[name]
                rank_rows.append([rank,split,name,x["n"],fmt(x.get("mean")),fmt(x.get("sd")),fmt(x.get("mcse")),interval(x)])
    add(table(["秩","划分","指标","有效数","均值","SD","MCSE","95% MC 区间"],rank_rows))
    add(table(["秩","各类解释方差","各类理论 Frobenius 截断误差","名义参数","平均秒","留出 ARI vs rank-4","配对区间"],[
        [r,v["explained"],v["truncation"],v["parameters"],fmt(v["runtime"].get("mean")),fmt(v["paired_ari_vs_rank4"]["test"].get("mean")),
         interval(v["paired_ari_vs_rank4"]["test"])] for r,v in findings["rank"].items()]))
    add("秩敏感性是已知真实参数的 Oracle 比较。旧 rank-4 与 full 直接读取，积分实现和计时环境存在差异，秩间墙钟仅作描述。未使用任何高秩 MLE。")
    section("计数响应恢复")
    diag=OUT/"reports/COUNT_FAILURE_DIAGNOSIS.md"
    add(diag.read_text().split("\n",1)[1].strip() if diag.exists() else "恢复诊断进行中。")
    recovery=OUT/"reports/COUNT_RECOVERY_REPORT.md"
    if recovery.exists():
        add(recovery.read_text().split("\n",1)[1].strip())
    section("综合解释与审阅问题")
    test=main["classification"]["test"]
    add(f"主实验 MLE 的留出 ARI 为 {test['mle']['ari']['mean']:.4f}，与 PCA Oracle 的差为 {main['paired_gaps']['test']['pca-mle']['mean']:.4f}。"
        f"副对角符号恢复率 {main['recovery']['curve_sign']['mean']:.4f}，完整 D 误差 {main['recovery']['full_relative']['mean']:.4f}。"
        "较高的符号恢复与仍可观的完整矩阵误差并存。多起点、局部认证与参数错设各有不同解释，无法从 Oracle 差值独立识别其份额。"
        "应重点审阅弱固定效应与缩短访视的代价、错误 K 时保留的分组、VB 的协方差恢复及区间校准、计数的极端信息稀疏。")
    result="\n\n".join(parts)+"\n"
    (PACKAGE/"COMPREHENSIVE_REVIEW.md").write_text(result)
    (EXT/"reports/COMPREHENSIVE_REVIEW.md").write_text(result)
    for name in ("COUNT_FAILURE_DIAGNOSIS.md","COUNT_RECOVERY_REPORT.md"):
        if (OUT/"reports"/name).exists():
            shutil.copy2(OUT/"reports"/name,PACKAGE/name)
    target=PACKAGE/"figures"
    target.mkdir(exist_ok=True)
    for folder in (EXT/"tasks/analysis/figures",EXT/"beamer-ready"):
        for item in folder.glob("*.pdf"):
            shutil.copy2(item,target/item.name)


if __name__=="__main__":
    run()
