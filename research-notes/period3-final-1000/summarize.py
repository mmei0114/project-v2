"""Read verified case results and materialize Monte Carlo estimates and reports."""
import argparse
from collections import Counter
import json
from math import sqrt
from pathlib import Path

import numpy as np
from scipy.stats import t

ROOT=Path("results/period3-final-1000")
N=1000
METHODS=("mle","full","pca","marginal")
PHASES=("train","test")
METRICS=("ari","accuracy","fixed","covariance","brier","log_per_subject","entropy")
RECOVERY=("beta_rmse","pi_rmse","full_relative","pca_relative","nonzero_contrast_error",
          "offdiag_relative","projection","longitudinal_relative","diagonal_rmse",
          "signed_offdiag_correlation","signed_offdiag_accuracy","curve_rmse","curve_correlation","curve_sign")
QUANTILES=[.01,.05,.10,.25,.50,.75,.90,.95,.99]


def read(p):
    return json.loads(p.read_text())


def write(p,v):
    tmp=p.with_suffix(".tmp")
    tmp.write_text(json.dumps(v,indent=2,allow_nan=False)+"\n")
    tmp.replace(p)


def scalar(x):
    return float(np.mean(x)) if x is not None else None


def angle(recovery,cls,h):
    a=recovery["covariance_by_class"][cls]["angles"]
    return a[h] if a is not None else None


def stats(values, denominator):
    a=np.asarray([x for x in values if x is not None and np.isfinite(x)],float)
    n=len(a)
    out=dict(n=n,missing=denominator-n)
    if not n:
        return out
    mu=float(a.mean())
    out.update(mean=mu,median=float(np.median(a)),min=float(a.min()),max=float(a.max()),
               quantiles={str(q):float(v) for q,v in zip(QUANTILES,np.quantile(a,QUANTILES))})
    if n>1:
        sd=float(a.std(ddof=1))
        mcse=sd/sqrt(n)
        width=float(t.ppf(.975,n-1)*mcse)
        out.update(sd=sd,mcse=mcse,mean_ci95=[mu-width,mu+width])
    return out


def rate(count,n):
    if not n:
        return dict(count=count,n=n)
    p=count/n
    z=1.959963984540054
    scale=1+z*z/n
    center=(p+z*z/(2*n))/scale
    radius=z*sqrt(p*(1-p)/n+z*z/(4*n*n))/scale
    return dict(count=count,n=n,rate=p,wilson95=[max(0.,center-radius),min(1.,center+radius)])


def recovery(x):
    p=x["recovery"]
    curves=p["subdiagonal"]
    return p|{f"curve_{k}":scalar(curves[k]) for k in ("rmse","correlation","sign")}


def getrow(x,p,m,k,strict):
    if strict and m in ("pca","full") and not x["oracle_precision"][p][m]:
        return None
    return x["assessment"][p][m][k]


def gather(ids=None):
    folders=sorted((ROOT/"replications").glob("replication_*"))
    result=[]
    terminal=[]
    for f in folders:
        if (f/"COMPLETE.json").exists():
            m=read(f/"COMPLETE.json")
            if ids is not None and m["meta"]["rep"] not in ids:
                continue
            v=read(f/"evaluation.json")
            if m["meta"]!=v["meta"]:
                raise ValueError(f"Metadata mismatch in {f}")
            result.append(v|{"status":m,"fit":read(f/"fit.json")})
        elif (f/"TERMINAL_ERROR.json").exists():
            terminal.append(read(f/"TERMINAL_ERROR.json"))
    return result,terminal


def aggregate(rows,denom):
    outcome={p:{m:{k:stats([getrow(x,p,m,k,True) for x in rows],denom) for k in METRICS}
                  |{"recall":[stats([x["assessment"][p][m]["recall"][j]
                                   for x in rows if m not in ("full","pca") or x["oracle_precision"][p][m]],denom) for j in range(4)],
                    "confusion":sum((np.array(x["assessment"][p][m]["confusion"]) for x in rows
                                   if m not in ("full","pca") or x["oracle_precision"][p][m]),np.zeros((4,4),int)).tolist(),
                    "precision_failed":sum(m in ("full","pca") and not x["oracle_precision"][p][m] for x in rows)}
                for m in METHODS} for p in PHASES}
    values=[recovery(x) for x in rows]
    gaps={}
    for p in PHASES:
        gaps[p]={}
        for a,b in (("full","pca"),("pca","mle")):
            paired=[]
            for x in rows:
                u,v=(getrow(x,p,m,"ari",True) for m in (a,b))
                if u is not None and v is not None:
                    paired.append(u-v)
            gaps[p][f"{a}-{b}"]=stats(paired,denom)
    out=dict(n=len(rows),denominator=denom,classification=outcome,paired_gaps=gaps,
             recovery={k:stats([scalar(v.get(k)) for v in values],denom) for k in RECOVERY},
             timing={k:stats([x["status"][k] for x in rows],denom)
                     for k in ("fit_seconds","oracle_seconds","elapsed_seconds","peak_rss")},
             latent={p:{k:stats([x["latent"][p][k] for x in rows],denom)
                        for k in ("covariance","covariance_ari","brier","entropy")} for p in PHASES},
             oracle_point_estimates_including_precision_failures={p:{m:{k:stats([getrow(x,p,m,k,False) for x in rows],denom)
                               for k in METRICS} for m in ("full","pca")} for p in PHASES},
             zero_recall={p:{m:rate(sum(0 in x["assessment"][p][m]["recall"] for x in rows
                           if m not in ("full","pca") or x["oracle_precision"][p][m]),
                           sum(m not in ("full","pca") or x["oracle_precision"][p][m] for x in rows)) for m in METHODS} for p in PHASES})
    if rows:
        curves=np.asarray([v["subdiagonal"]["curves"] for v in values])
        target=np.asarray(values[0]["subdiagonal"]["truth"])
        m=curves.mean(0)
        out["subdiagonal"]=dict(mean=m.tolist(),bias=(m-target).tolist(),sd=curves.std(0,ddof=1).tolist() if len(rows)>1 else None,
                                predictive_quantiles=np.quantile(curves,[.025,.975],axis=0).tolist(),truth=target.tolist())
        for k in ("beta_bias","pi_bias"):
            out[k]=np.mean([v[k] for v in values],axis=0).tolist()
        out["principal_angles"]={str(j+1):[stats([angle(v,j,h) for v in values],denom)
                                            for h in range(4)] for j in range(4)}
    return out


def number(s,k="mean"):
    return f"{s[k]:.5g}" if k in s else "—"


def record(s):
    return " | ".join([str(s["n"]),str(s["missing"]),*(number(s,k) for k in ("mean","sd","mcse","median","min","max")),
        ", ".join(number(s.get("quantiles",{}),str(q)) for q in QUANTILES),
        ", ".join(f"{v:.5g}" for v in s.get("mean_ci95",[])) or "—"])


def tables(data):
    lines=["| 项目 | 分母 | 缺失 | 均值 | SD | MCSE | 中位 | 最小 | 最大 | 分位数 1/5/10/25/50/75/90/95/99% | 均值 95% 区间 |",
           "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|"]
    lines += [f"| {name} | {record(s)} |" for name,s in data]
    return "\n".join(lines)


def benchmark_table():
    path=ROOT/"benchmark/selection.json"
    if not path.exists():
        return "并发基准尚未完成。"
    b=read(path)
    lines=[f'基准选择 {b["workers"]} workers，最快已测吞吐量为 {b["throughput"]:.2f} 组/小时。',
           "", "| 并发 | 完成 | 总秒 | 组/小时 | 最大 worker RSS GiB |", "|---:|---:|---:|---:|---:|"]
    lines += [f'| {z["workers"]} | {z["completed"]} | {z["elapsed_seconds"]:.1f} | {z["throughput"]:.2f} | {z["max_worker_bytes"]/2**30:.2f} |' for z in b["measured"]]
    return "\n".join(lines)


def reports(s,rows,terminal,milestone):
    a,c=s["all"],s["certified_only"]
    stat_text=[]
    for label,d in (("完整结果",a),("仅认证通过",c)):
        stat_text += [f"## {label}", "", tables(
            [(f"{p} {m} {k}",v) for p,pp in d["classification"].items() for m,mm in pp.items()
             for k,v in mm.items() if k in METRICS] +
            [(f"{p} {m} recall {j+1}",v) for p,pp in d["classification"].items() for m,mm in pp.items()
             for j,v in enumerate(mm["recall"])] +
            [(f"{p} {m}",v) for p,pp in d["paired_gaps"].items() for m,v in pp.items()] +
            [(f"{p} 真实随机效应 {k}",v) for p,pp in d["latent"].items() for k,v in pp.items()] +
            [(k,v) for k,v in d["recovery"].items()]),""]
    head=f"# Period-3 正式实验 · {milestone} 组里程碑"
    executive=[head,"",f'完整结果 {len(rows)} 组，终端异常 {len(terminal)} 组。MLE 认证 {s["certification"]["count"]}/{s["certification"]["n"]}。',
               "", "| 方法 | 训练 ARI | 留出 ARI | 四类准确率 | 固定效应分组 | 协方差分组 | Brier | 每人对数得分 |",
               "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for m in METHODS:
        scores=[a["classification"][p][m][k] for p,k in [("train","ari")]+[("test",k) for k in METRICS[:-1]]]
        executive.append(f"| {m} | "+" | ".join(f'{number(v)} ± {number(v,"mcse")}' for v in scores)+" |")
    mle=a["classification"]["test"]["mle"]["ari"]
    executive+=["",f'归档 pilot 的 MLE 平均留出 ARI 为 0.6940。当前估计为 {number(mle)}，均值区间 {mle.get("mean_ci95",[])}。',
                f'PCA Oracle 减 MLE 平均 ARI 为 {number(a["paired_gaps"]["test"]["pca-mle"])}。',
                f'相对于满秩真值的协方差误差均值为 {number(a["recovery"]["full_relative"])}，副对角线 RMSE 为 {number(a["recovery"]["curve_rmse"])}。',
                "有限样本 Oracle ARI 可高可低。分类差距描述固定算法、有限样本拟合和谱截断的综合差异。"]
    if milestone<N:
        (ROOT/"reports"/f"milestone-{milestone:04d}.md").write_text("\n".join(executive+["",benchmark_table()])+"\n")
        return
    folder=ROOT/"reports"
    stats_md="# Monte Carlo 统计分析\n\n"+"\n".join(stat_text)
    conv="# 数值认证\n\n"+f'认证率及 Wilson 区间 {s["certification"]}\n\n失败项 {s["certificate_failures"]}。单个终点可以多项失败。'
    runtime="# 计算效率\n\n"+benchmark_table()+"\n\n"+tables(a["timing"].items())
    failure="# 稀有事件和尾部\n\n"+f'留出零召回 {a["zero_recall"]["test"]}\n\n终端异常 {terminal}\n\n低 ARI 与高恢复误差尾部 {s["tails"]}。'
    repl="# 复现\n\n使用归档代码、运行环境及 seed manifest。逐组状态和哈希须在本地同步后核验。\n"
    overview="\n".join(executive)
    index=["# 正式研究报告","",overview,"","[统计分析](statistical_analysis.md) · [数值认证](convergence_report.md) · [计算效率](runtime_report.md) · [失败分析](failure_analysis.md) · [复现](reproducibility.md)"]
    images=sorted((ROOT/"figures").glob("*.png"))
    index+=["",*(f"![{p.stem}](../figures/{p.name})" for p in images)]
    for name,content in dict(report="\n".join(index),executive_summary=overview,statistical_analysis=stats_md,
                             convergence_report=conv,runtime_report=runtime,failure_analysis=failure,reproducibility=repl).items():
        (folder/f"{name}.md").write_text(content+"\n")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--milestone",type=int,default=N)
    parser.add_argument("--verify-summary",type=Path)
    args=parser.parse_args()
    m=args.milestone
    p=ROOT/"summaries"/f"milestone-{m:04d}.json"
    ids=set(read(p)["completed"]) if p.exists() and m<N else None
    rows,terminal=gather(ids)
    cert=[x for x in rows if x["status"]["mle_certified"]]
    n=N if m==N else len(rows)
    values=[(r["meta"]["rep"],r["assessment"]["test"]["mle"]["ari"],r["recovery"]["full_relative"]) for r in rows]
    s=dict(all=aggregate(rows,n),certified_only=aggregate(cert,len(cert)),terminal=terminal,
           certification=rate(len(cert),len(rows)),
           certificate_failures=dict(Counter(k for x in rows for k,v in x["fit"]["certificate"]["criteria"].items() if not v)),
           tails=dict(low_ari=sorted(values,key=lambda x:x[1])[:10],
                      high_covariance_error=sorted(values,key=lambda x:x[2],reverse=True)[:10]),
           seed_order=[x["meta"]["rep"] for x in rows])
    if args.verify_summary:
        write(args.verify_summary,s)
        return
    write(ROOT/"summaries"/("summary.json" if m==N else f"estimates-{m:04d}.json"),s)
    if m==N and rows:
        from figures import plot
        plot(rows,s)
    reports(s,rows,terminal,m)


if __name__=="__main__":
    main()
