"""Summarize recovered count endpoints, historical preflights and same-data contrasts."""
from datetime import datetime, timezone
import csv
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"period3-final-extension"))
from common import ROOT as OLD, read, source
from report import stat, table, fmt, interval, baselines
from diagnose import OUT, certificate_values

FAMILIES=("poisson","nb")
FIELDS=("ari","accuracy","fixed","covariance","brier","classification_log_score","log_per_subject")
REC=("beta_rmse","pi_rmse","full_relative","pca_relative","nonzero_contrast_error","projection","longitudinal_relative")


def score(x, key):
    if key.startswith("curve_"):
        import numpy as np
        a=x.get("subdiagonal",{}).get(key.removeprefix("curve_"))
        return float(np.mean(a)) if a is not None else None
    return x.get(key)


def summarize():
    manifest=read(OLD/"manifest/tasks.json")
    state=read(OUT/"monitor/queue.json") or {"state":"PENDING","active":{},"completed":{}}
    retry=read(OUT/"monitor/queue-poisson.json")
    if retry:
        for name in ("active","completed"):
            state[name]={**{k:v for k,v in state[name].items() if not k.startswith("poisson-")},**retry[name]}
    title="## "
    prose=["# 计数响应恢复结果","生成时间（UTC） "+datetime.now(timezone.utc).isoformat(timespec="seconds")+".",
           "每种响应使用原 S10 的训练与留出数据、数值种子和真值。ID 36 的原失败单独保留。修复后完整认证、四项 Oracle 数值核验及 ID 74 独立验证是继续派发的门槛。"]
    taskrows=[]
    scenarios=[]
    for family in FAMILIES:
        prose.append(title+family)
        historical=read(OLD/"tasks"/f"sensitivity-{family}-0036"/"result.json")
        hs=historical["metrics"]["test"]
        prose.append(f"历史 ID 36 的留出 ARI {hs['ari']:.6g}，满秩协方差误差 {historical['covariance']['full_relative']:.6g}，记为未认证。")
        rows=[]
        header=["ID","状态","训练 ARI","留出 ARI","相对 Bernoulli ΔARI","固定组","协方差组","Brier","分类负 Log Score",
                *REC,"曲线 RMSE","曲线符号","得分","信息下界","参照差","PCA/Full 训练及留出","秒","峰值 GiB"]
        available={}
        allowed=bool(state["completed"].get(f"{family}-0074",{}).get("passed"))
        for i in manifest["S10"]:
            key=f"{family}-{i:04d}"
            folder=OUT/"cases"/key
            current=state["completed"].get(key) or state["active"].get(key) or {}
            result=read(folder/"result.json")
            if result:
                available[i]=result
                m=result["metrics"]["test"]
                cov=result["covariance"]
                a=certificate_values(read(folder/"certificate.json"))
                o=" / ".join(str(result["oracles"][s+"_"+name]["passed"]) for s in ("train","test") for name in ("pca","full"))
                detail=("认证通过" if result["certified"] else "未认证") + ("，四 Oracle 通过" if all(v["passed"] for v in result["oracles"].values()) else "，Oracle 未通过")
                delta=m["ari"]-read(source(i)/"evaluation.json")["assessment"]["test"]["mle"]["ari"]
                rows.append([i,detail,fmt(result["metrics"]["train"]["ari"]),fmt(m["ari"]),fmt(delta),fmt(m["fixed"]),fmt(m["covariance"]),
                    fmt(m["brier"]),fmt(m["classification_log_score"]),*map(lambda k:fmt(score(cov,k)),(*REC,"curve_rmse","curve_sign")),
                    fmt(a["score"]),fmt(a["info_lower"]),fmt(a["gap"]),o,fmt(result["profile"]["wall_seconds"]),fmt(result["profile"]["peak_rss_bytes"]/2**30)])
            else:
                name=current.get("state",current.get("phase","待前置核验"))
                rows.append([i,name]+["—"]*(len(header)-2))
        prose.append(table(header,rows))
        taskrows.extend([[family,*row] for row in rows])
        usable=available if allowed else {}
        aggregate=[]
        for k in (*FIELDS,*REC,"curve_rmse","curve_sign"):
            values=[]
            for i,r in usable.items():
                b=read(source(i)/"evaluation.json")
                if k in FIELDS:
                    x=r["metrics"]["test"].get(k)
                    y=baselines(i,"test").get(k) if k!="log_per_subject" else None
                else:
                    x,y=score(r["covariance"],k),score(b["recovery"],k)
                values.append((x,y))
            base=stat([x for x,_ in values],10)
            p=stat([x-y for x,y in values if x is not None and y is not None],10)
            aggregate.append([k,base["n"],fmt(base.get("mean")),fmt(base.get("sd")),fmt(p.get("mean")),fmt(p.get("mcse")),interval(p),p["n"]])
        if not usable:
            prose.append("该族正式派发尚未通过，因此不提供场景总体估计。可计算预检如上。")
        else:
            prose.append(table(["指标","结果数","均值","SD","差","差 MCSE","95% 配对区间","有效配对"],aggregate))
        scenarios.append([family,len(available),sum(r["certified"] for r in available.values()),len(usable)])
    prose.insert(3,table(["响应","新可计算记录","新认证","正式纳入"],scenarios))
    prose.append("不同响应族的绝对联合 log likelihood 分开解释。可分性同时受链接、随机效应、过度离散和响应信息量影响。")
    if state["state"]=="FINISHED" and (not retry or retry["state"]=="FINISHED"):
        prose.append("计算队列已结束。未运行的计划项保留在终态清单中。")
    (OUT/"reports/COUNT_RECOVERY_REPORT.md").write_text("\n\n".join(prose)+"\n")
    package=OUT/"review-package"
    package.mkdir(exist_ok=True)
    with (package/"count-recovery-cases.csv").open("w") as f:
        csv.writer(f).writerows([["family",*header],*taskrows])


if __name__=="__main__":
    summarize()
