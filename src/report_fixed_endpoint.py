"""Reports of frozen endpoint criteria and the untouched validation gate."""
from collections import Counter
import json

import numpy as np

from study import atomic_json
from validate_fixed_endpoint import CONFIG, ROOT, STUDY, digest, protocol, read


def brief(row):
    out = dict(rep=row["rep"],method=row["method"],seconds=row["seconds"])
    if "error" in row:
        return dict(out,error=row["error"],certified=False,criteria={})
    cert = row["certificate"]
    run = row["run"]
    fixed = row["deterministic"]
    chains = row["chains"]["full"][-1]
    m = fixed["maps"][-1]
    hist = row["historical_certificate"]
    return dict(
        out, **cert, historic=hist["certified"] if hist is not None else None,
        px_status=(run.get("starting") or {}).get("status"),
        newton_status=(run.get("joint") or {}).get("status"),
        px_steps=len((run.get("starting") or {}).get("trajectory",[])),
        newton_steps=len((run.get("joint") or {}).get("trajectory",[])),
        likelihood=row["likelihood"]["hermite"][-1]["ll"],
        hermite_difference=abs(row["likelihood"]["hermite"][-1]["ll"]-
                               row["likelihood"]["hermite"][-2]["ll"]),
        rqmc_difference=max(abs(a["ll"]-row["likelihood"]["hermite"][-1]["ll"])
                            for a in row["likelihood"]["rqmc"][-2:]),
        information_eigen_lower=row["information"]["lower"],
        information_eigen=row["information"]["orders"][-1]["eigen_min"],
        map_step=m["step"],map_q_gain=m["q_gain"],mstep=m["residual"],
        map_agreement=fixed["difference"],map_likelihood=fixed["likelihood"],
        chain_q=chains["q"],historical_stochastic=run.get("last_rejected_stochastic"),
        post_newton_steps=run.get("last_accepted_px_after_newton"),
        fit_seconds=run["optimization_seconds"],
        recovery={k:row["recovery"][k] for k in
                  ("ari","brier","beta_rmse","rel_D","fixed","covariance","test_logscore")}
                 if row.get("recovery") else None,
    )


def show(num,places=3):
    return f"{num:.{places}f}" if num is not None else "—"


def failures(r):
    if "error" in r:
        return "执行错误"
    names = dict(independent_likelihood="独立积分",identifiable_score="可识别得分",
                 interior="内部点",observed_information="观测信息",
                 deterministic_px="确定性 PX",independent_chains="独立 MCMC",
                 local_reference="局部参照",accepted_move_audit="接受步审计")
    return "、".join(names[k] for k,v in r["criteria"].items() if not v) or "—"


def render(report):
    lines = ["# 固定参数的统一终点认证", "",
             "算法停止后保持参数不变。统一认证使用独立似然、可识别得分、观测信息、确定性 PX、局部参照和独立 MCMC。",
             "历史列引用原实验记录，事后审计不进入新验证的 9/10 门槛。", "",
             "## 第 11–20 组的端到端验证", "",
             "| 数据集 | 审计似然 | 得分残差 | 信息最小特征值扣除差异量 | 确定性协方差位移 | 保守参照差 | 拟合秒 | Newton 停止 | 认证 | 未通过项 |",
             "|---:|---:|---:|---:|---:|---:|---:|---|---|---|"]
    for r in report["validation"]:
        lines.append(f'| {r["rep"]+1} | {show(r.get("likelihood"))} | {show(r.get("invariant_score"),6)} | '
            f'{show(r.get("information_eigen_lower"),5)} | {show(r.get("map_step",{}).get("covariance"),6)} | '
            f'{show(r.get("conservative_gap"))} | {show(r.get("fit_seconds"),1)} | {r.get("newton_status") or "—"} | '
            f'{"通过" if r["certified"] else "未通过"} | {failures(r)} |')
    lines += ["","### 逐组的固定点精度与采样诊断","",
              "| 数据集 | GH 阶数差 | RQMC 最大差 | PX 权重位移 | PX 固定效应位移 | PX 的 Q 增益 | PX 似然增益上界 | 固定 Q R-hat | 固定 Q ESS | 固定 Q MCSE |",
              "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in report["validation"]:
        q,step = r.get("chain_q",{}),r.get("map_step",{})
        lines.append(f'| {r["rep"]+1} | {show(r.get("hermite_difference"))} | {show(r.get("rqmc_difference"))} | '
            f'{show(step.get("pi"),6)} | {show(step.get("beta"),6)} | {show(r.get("map_q_gain"),5)} | '
            f'{show(r.get("map_likelihood",{}).get("upper"),5)} | {show(q.get("rhat"),4)} | '
            f'{show(q.get("ess"),0)} | {show(q.get("mcse"),5)} |')
    lines += ["","| 数据集 | PX 接受步数 | Newton 接受步数 | 优化与完整审计秒 |",
              "|---:|---:|---:|---:|"]
    for r in report["validation"]:
        lines.append(f'| {r["rep"]+1} | {r.get("px_steps","—")} | {r.get("newton_steps","—")} | '
                     f'{show(r["seconds"],1)} |')
    recovery_keys = ("ari","brier","beta_rmse","rel_D","fixed","covariance","test_logscore")
    lines += ["","### 留存的 Assessment 指标","",
        "| 数据集 | 训练 ARI | 训练 Brier | 固定效应 RMSE | 相对协方差误差 | 固定效应分组 | 协方差分组 | 留出集每受试者对数得分 |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in report["validation"]:
        if r.get("recovery"):
            values = (show(r["recovery"][k],4) for k in recovery_keys)
            lines.append(f'| {r["rep"]+1} | '+" | ".join(values)+" |")
    closing = [x for x in report["validation"] if "chain_q" in x]
    if closing:
        qmcse = [x["chain_q"]["mcse"] for x in closing]
        med = float(np.median([x["fit_seconds"] for x in closing]))
        lines.append(f"\n现有 {len(closing)} 个可评价终点的优化中位用时为 {med:.0f} 秒，"
                     f"固定 Q 的 MCSE 范围为 {min(qmcse):.5f}–{max(qmcse):.5f} nats。")
    gate = report["rollout"]
    verdict = ("满足" if gate["authorized"] else
               "未满足" if gate["finished"]==gate["expected"] else "等待全部审计")
    lines.extend(["",f'已完成 {gate["finished"]}/10，认证 {gate["passed"]}/10。标准为至少 '
                  f'{gate["minimum"]}/10 通过，且所有独立数值精度核验一致。'
                  f'扩展条件{verdict}。',"",
                  "## 原比较实验的事后统一审计","",
                  "| 方法 | 已审计 | 原认证通过 | 事后规则通过 |",
                  "|---|---:|---:|---:|"])
    for m,c in report["retrospective_counts"].items():
        lines.append(f'| {m} | {c["completed"]} | {c["historical"]} | {c["new"]} |')
    lines += ["",
                  "| 数据集 | 方法 | 原认证 | 事后认证 | PX 确定性最大协方差位移 | GH9 配对似然增益 | 旧随机候选协方差位移 | 旧随机 Q 上界 | 未通过项 |",
                  "|---:|---|---|---|---:|---:|---:|---:|---|"]
    for r in report["retrospective"]:
        g = r.get("map_likelihood",{}).get("hermite",[None])[-1]
        old = r.get("historical_stochastic") or {}
        lines.append(f'| {r["rep"]+1} | {r["method"]} | {"通过" if r.get("historic") else "未通过"} | '
            f'{"通过" if r["certified"] else "未通过"} | {show(r.get("map_step",{}).get("covariance"),6)} | '
            f'{show(g,6)} | {show(old.get("cov_change"),6)} | {show(old.get("q_upper"),5)} | {failures(r)} |')
    lines += ["","joint 列审计最后一次 Newton 后的状态。第 7 组在旧实验中额外接受过一次 PX 更新，"
                  "该组表中的旧随机拒绝记录因此来自邻近的后续锚点。配对积分的实测差异解释数值可分辨性。",
              "数值审计记录包括条件 M 步残差、归一化信息与固定点误差、局部参照及链上的分统计量结果。"]
    if report["missing"]:
        lines.extend(["",f'尚有 {len(report["missing"])} 项记录待完成。'])
    rollout = report.get("formal")
    if rollout:
        lines.extend(["","## 正式复跑结果","",
                      "| 场景 | 完成 | 计划 | 通过认证 |","|---|---:|---:|---:|"])
        for name,x in rollout.items():
            lines.append(f'| {name} | {x["finished"]} | {x["expected"]} | {x["certified"]} |')
        lines.extend(["","### 跨重复的 Assessment 汇总","",
                      "| 场景 | 配对估计数 | ARI | Brier | 固定效应 RMSE | 相对协方差误差 | 固定效应分组 | 协方差分组 |",
                      "|---|---:|---:|---:|---:|---:|---:|---:|"])
        for name,x in rollout.items():
            keys = ("ari","brier","beta_rmse","rel_D","fixed","covariance")
            vals = [show((x["assessment"].get(k) or {}).get("mean"),4) for k in keys]
            lines.append(f'| {name} | {x["with_estimates"]} | '+" | ".join(vals)+" |")
        lines.append("\n汇总纳入该场景所有成功生成估计的拟合。各指标的跨重复标准差见 JSON。")
        lines.extend(["", "### 逐拟合的终点和停止原因", "",
                      "| 场景 | 数据集 | 独立审计似然 | 可识别得分残差 | 信息下界 | PX 协方差位移 | 局部参照差 | 拟合秒 | 含审计秒 | PX 停止 | Newton 停止 | 认证 | 未通过项 |",
                      "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---|---|"])
        for scenario, rows in report["formal_endpoints"].items():
            for r in rows:
                lines.append(f'| {scenario} | {r["rep"]+1} | {show(r.get("likelihood"))} | '
                    f'{show(r.get("invariant_score"),6)} | {show(r.get("information_eigen_lower"),6)} | '
                    f'{show(r.get("map_step",{}).get("covariance"),6)} | '
                    f'{show(r.get("conservative_gap"))} | {show(r.get("fit_seconds"),1)} | '
                    f'{show(r["seconds"],1)} | {r.get("px_status") or "—"} | {r.get("newton_status") or "—"} | '
                    f'{"通过" if r["certified"] else "未通过"} | {failures(r)} |')
        lines.extend(["", "### 逐拟合的积分精度和固定参数 MCMC", "",
                      "| 场景 | 数据集 | GH 阶数差 | RQMC 最大差 | PX 似然增益上界 | 固定 Q R-hat | 固定 Q ESS | 固定 Q MCSE |",
                      "|---|---:|---:|---:|---:|---:|---:|---:|"])
        for scenario, rows in report["formal_endpoints"].items():
            for r in rows:
                q = r.get("chain_q",{})
                lines.append(f'| {scenario} | {r["rep"]+1} | {show(r.get("hermite_difference"),5)} | '
                    f'{show(r.get("rqmc_difference"),5)} | {show(r.get("map_likelihood",{}).get("upper"),5)} | '
                    f'{show(q.get("rhat"),4)} | {show(q.get("ess"),0)} | {show(q.get("mcse"),5)} |')
    (ROOT/"report.md").write_text("\n".join(lines)+"\n")


def formal_counts(cfg,signature):
    study = read(STUDY)
    out, endpoints = {}, {}
    for name in ["main",*cfg["sensitivity_scenarios"]]:
        expected = study["primary_reps" if name=="main" else "sensitivity_reps"]
        root = ROOT if name=="main" else ROOT/name
        rows = []
        for i in range(expected):
            path = root/f"hybrid-{i:02d}.json"
            if path.is_file():
                row = read(path)
                assert row["protocol_sha256"]==signature
                rows.append(row)
        estimates = [x["recovery"] for x in rows if x.get("recovery")]
        stats = {}
        for key in ("ari","brier","beta_rmse","rel_D","fixed","covariance","test_logscore"):
            v = np.array([x[key] for x in estimates if x.get(key) is not None])
            if v.size:
                stats[key] = dict(n=int(v.size),mean=float(v.mean()),
                                  sd=float(v.std(ddof=1)) if v.size>1 else None)
        out[name] = dict(finished=len(rows),expected=expected,with_estimates=len(estimates),
                         assessment=stats,
                         certified=sum(x.get("certificate",{}).get("certified",False) for x in rows))
        endpoints[name] = [brief(row) for row in rows]
    return out, endpoints


def main():
    cfg = protocol()
    signature = digest(CONFIG)
    validation, retro, missing = [],[],[]
    tasks = [(r,"hybrid",validation) for r in cfg["validation_replicates"]]
    tasks += [(r,m,retro) for r in cfg["retrospective_replicates"] for m in cfg["methods"]]
    for rep,m,group in tasks:
        path = ROOT/f"{m}-{rep:02d}.json"
        if not path.is_file():
            missing.append(path.name)
            continue
        record = read(path)
        assert record["protocol_sha256"]==signature
        group.append(brief(record))
    gate = dict(finished=len(validation),expected=len(cfg["validation_replicates"]),
                passed=sum(x["certified"] for x in validation),minimum=cfg["minimum_certified"],
                integral_ok=all(x["criteria"].get("independent_likelihood",False) for x in validation),
                moves_ok=all(x["criteria"].get("accepted_move_audit",False) for x in validation))
    gate["authorized"] = (gate["finished"]==gate["expected"] and gate["passed"]>=gate["minimum"]
                          and gate["integral_ok"] and gate["moves_ok"])
    counts = {m:dict(completed=sum(r["method"]==m for r in retro),
                     historical=sum(r["method"]==m and bool(r.get("historic")) for r in retro),
                     new=sum(r["method"]==m and r["certified"] for r in retro))
              for m in cfg["methods"]}
    report = dict(protocol_sha256=signature,validation=validation,retrospective=retro,
                  retrospective_counts=counts,
                  rollout=gate,missing=missing,
                  failures=dict(Counter(k for x in validation for k,v in x["criteria"].items() if not v)))
    if gate["authorized"]:
        report["formal"], report["formal_endpoints"] = formal_counts(cfg,signature)
    atomic_json(ROOT/"summary.json",report)
    render(report)
    print(json.dumps(dict(rollout=gate,retrospective=len(retro),missing=missing),ensure_ascii=False))


if __name__=="__main__":
    main()
