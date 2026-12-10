"""Render the joint-refinement comparison and its independent accuracy checks."""
from collections import Counter
import hashlib
import json

from guarded_validation import ROOT as BASE
from joint_validation import CONFIG, ROOT, high_values, read
from study import atomic_json

NAMES = {"pxmcem":"Adaptive PX-MCEM", "pxsquare":"Guarded PX + SQUAREM",
         "joint":"Joint observed Newton + PX", "cold_joint":"Cold-start PX → Newton → PX"}


def f(x,d=3):
    return f"{x:.{d}f}" if x is not None else "—"


def one(row):
    rep, method = row["rep"],row["method"]
    result = dict(rep=rep,method=method,status=row["status"])
    if "error" in row:
        return dict(result,error=row["error"],certified=False,reached=False)
    end = high_values(row["endpoint"])
    run = row["stochastic"]
    last_try = run["attempts"][-1] if run["attempts"] else None
    last_accepted = next((a for a in reversed(run["attempts"]) if a["route"]),None)
    chains = list(row["terminal_chains"][-1]["rows"].values())
    reference = read(BASE/f"pxsquare-{rep:02d}.json")
    stage_counts = Counter(x["stage"] for x in row["trail"])
    late = [x["cov_change"] for x in run["trajectory"][-3:]]
    window = max(late) if late else None
    accuracy = row["first"]
    newton = row["joint"]
    terminal_chain = row["terminal_chains"][-1]
    score = max(x["invariant"] for x in end)
    recovery = row["recovery"]
    keys = ("train_ll","beta_rmse","rel_D","ari","brier","fixed","covariance","test_logscore")
    changes = {k:recovery[k]-reference["metrics"][k] for k in keys}
    return dict(result,reached=accuracy is not None,final_accuracy=row["final_accuracy"],
                first=accuracy, ll=end[0]["ll"],score=score, target=row["target"],
                reference_gap=row["certificate"]["conservative_reference_gap"],
                audited_span=max(x["ll"] for x in end)-min(x["ll"] for x in end),
                cov_window=window, cov_window_size=len(late), count=dict(stage_counts),
                fit_seconds=row["optimization_seconds"],diagnosed_seconds=row["diagnosed_seconds"],
                total_seconds=row["total_seconds"],
                newton_seconds=newton["time"] if newton else None,
                newton_status=newton["status"] if newton else None,
                first_stage_status=(row.get("initial_px") or {}).get("status"),
                last_q=last_accepted["diagnostics"]["q_gain"] if last_accepted else None,
                last_attempt_q=last_try["diagnostics"]["q_gain"] if last_try else None,
                last_q_lower=last_try["q_lower"] if last_try else None,
                last_q_upper=last_try["q_upper"] if last_try else None,
                last_observed_gain=(last_try["observed_guard"][-1]["gains"]
                                    if last_try and last_try["observed_guard"] else None),
                mstep=(last_accepted or last_try or {}).get("residual"),
                rhat=max((x["rhat"] for x in chains if x["rhat"] is not None),default=None),
                ess=min((x["ess"] for x in chains if x["ess"] is not None),default=None),
                final_chain_passed=terminal_chain["passed"],coverage=row["certificate"],
                certified=row["certificate"]["certified"],
                recovery_change_from_checkpoint=changes)


def render(out):
    done, expected = len(out["comparisons"]),out["expected"]
    lines = ["# 六组失败终点的联合优化对照", "",
        f"已完成 {done}/{expected} 项配对延续运行。数据集编号从 1 开始。",
        "三个方案从同一先前未认证的参数向量出发。目标为存档局部数值参照的保守上界减 2 nats，"
        "并同时核验观测得分。通过完整认证还要求原定的 PX 稳定窗口、M 步残差和蒙特卡洛精度。",
        "本报告只评估选定的六组较难数据，扩展门槛仍以原先十组为分母，即至少 9/10 通过完整认证。",
        "", "## 交叉曲率与导数验证", "",
        "| 数据集 | 最小信息特征值 GH5 / GH7 | β–A 交叉块谱范数 | 固定 β 的载荷最小特征值 | 剖面 β 后的载荷最小特征值 | GH7 信息差分最大误差 |",
        "|---:|---:|---:|---:|---:|---:|"]
    for r in out["curvature"]:
        if "error" in r:
            lines.append(f'| {r["rep"]+1} | 计算错误 | — | — | — | — |')
            continue
        lo,hi = r["information"]
        lines.append(f'| {r["rep"]+1} | {f(lo["eigen_min"],4)} / {f(hi["eigen_min"],4)} | '
                     f'{f(hi["beta_loading_operator"],4)} | {f(hi["loading_min_conditional"],4)} | '
                     f'{f(hi["loading_min_profiled_beta"],4)} | {hi["max_fd"]:.2e} |')
    lines += ["","信息矩阵先按完整数据对角信息缩放。方向差分固定求积节点，比较得分变化与 Louis 信息乘积。",
        "", "### 同一起点的交叉块探针", "",
        "| 数据集 | 完整交叉曲率的单步增益 | β–A 交叉块置零的单步增益 | 两个接受步长 |",
        "|---:|---:|---:|---|"]
    for r in out["cross_probe"]:
        checks = [r["comparison"][m]["trials"][-1] for m in ("joint","beta_loading_cross_zeroed")]
        def gain(x):
            return f(x["numerical"]["checks"][-1]["gain"]) if x["accepted"] else "未核验"
        lengths = [f(x["fraction"]) if x["accepted"] else "—" for x in checks]
        lines.append(f'| {r["rep"]+1} | {gain(checks[0])} | {gain(checks[1])} | '
                     + " / ".join(lengths)+" |")
    lines += ["","该事后探针只改变信息矩阵的 β–A 交叉块。得分、阻尼下界、步长上限及积分规则相同。"
                 "方向仍可同时移动所有参数。结果只归因于局部单步，完整轨迹仍以上述三臂设计为准。",
        "", "## 终点与共同精度成本", "",
        "| 方法 | 完成 | 核验达到共同精度 | 完整认证 |",
        "|---|---:|---:|---:|"]
    for m,counts in out["method_counts"].items():
        lines.append(f'| {NAMES[m]} | {counts["finished"]} | {counts["reached"]} | {counts["certified"]} |')
    lines += ["",
        "| 数据集 | 方法 | 观测似然 | 保守参照差 | 得分残差 | 首次核验达标秒 | 终点达标 | 总拟合秒 | 终点审计后秒 | 完整认证 |",
        "|---:|---|---:|---:|---:|---:|---|---:|---:|---|"]
    rows = out["comparisons"]+out["cold"]
    for r in rows:
        first = (r.get("first") or {}).get("seconds")
        lines.append(f'| {r["rep"]+1} | {NAMES[r["method"]]} | {f(r.get("ll"))}'
                     f' | {f(r.get("reference_gap"))} | {f(r.get("score"),6)} | {f(first,1)} | '
                     f'{"达到" if r.get("final_accuracy") else "未达到"} | '
                     f'{f(r.get("fit_seconds"),1)} | {f(r.get("diagnosed_seconds"),1)} | '
                     f'{"通过" if r["certified"] else "未通过"} |')
    lines += ["","首次核验达标秒为达到同一似然和得分目标的累计拟合时间。独立核验使用高阶 GH 和随机化 Sobol。"
                 "数值积分的回顾核验时间包括在总流程记录里。并行运行的墙钟时间受资源争用影响。"
                 "600 秒为软预算，正在计算的抽样尝试或积分可以结束。",
        "保守目标附近，早期保存点和拟合终点的独立扰动积分可能给出不同判定。",
        "参照差为负表示新终点超过存档参照的保守上界，存档参照是局部比较基准。",
        "冷启动示范单独计入前置 PX 的全部成本，并采用基于本次更新的 Newton 停止规则。",
        "","## 认证与终止诊断","",
        "| 数据集 | 方法 | Newton 终止 | 最终 PX 终止 | 协方差窗口最大值（步数） | 最终链 R-hat | 最终链 ESS | Q 增益 R-hat | Q 增益 ESS | Q 增益 MCSE | M 步残差 |",
        "|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        q = r.get("last_q") or r.get("last_attempt_q") or {}
        lines.append(f'| {r["rep"]+1} | {NAMES[r["method"]]} | {r.get("newton_status") or "—"} | '
            f'{r["status"]} | {f(r.get("cov_window"),5)}（{r.get("cov_window_size",0)}） | '
            f'{f(r.get("rhat"),4)} | {f(r.get("ess"),0)} | {f(q.get("rhat"),4)} | '
            f'{f(q.get("ess"),0)} | {f(q.get("mcse"),4)} | '
            f'{f(r.get("mstep"),8)} |')
    lines += ["","Q 的 R-hat、ESS、上下界以及每次接受和拒绝的积分记录见逐运行 JSON 与 JSONL。"
                 "完整认证需要实际通过原定的三步接受窗口。缺步、未确认上升和预算耗尽均独立报告。",
        "", "### 混合算法最后一次 PX 尝试", "",
        "| 数据集 | 最后 Q 增益区间（nats） | 观测增益核验值（nats） |",
        "|---:|---|---|"]
    for r in out["comparisons"]:
        if r["method"]!="joint":
            continue
        gains = r.get("last_observed_gain") or []
        pair = [r.get("last_q_lower"),r.get("last_q_upper")]
        lines.append(f'| {r["rep"]+1} | '+" / ".join(f(x,4) for x in pair)+" | "
                     + (" / ".join(f(x,4) for x in gains) or "未触发")+" |")
    lines += [
        "", "### 事后终点曲率检查", "",
        "| 数据集 | 共同精度 | 终止 | 最小缩放信息特征值 GH5 / GH7 | GH7 得分范数 |",
        "|---:|---|---|---:|---:|"]
    for r in out["terminal_probe"]:
        lo,hi = r["audits"]
        lines.append(f'| {r["rep"]+1} | {"达到" if r["final_accuracy"] else "未达到"} | '
                     f'{r["stochastic_stop"]} | {f(lo["eigen_min"],5)} / {f(hi["eigen_min"],5)} | '
                     f'{f(hi["grad"],5)} |')
    lines += ["","此检查补充解释最终 PX 为什么可能找不到可证实的上升，原认证仍按冻结标准判定。",
        "","## 相对共同起点的恢复指标变化","",
        "| 数据集 | 方法 | β RMSE | 相对协方差误差 | ARI | Brier | 固定效应分组 | 协方差分组 |",
        "|---:|---|---:|---:|---:|---:|---:|---:|"]
    for r in out["comparisons"]:
        if "error" in r:
            continue
        change = r["recovery_change_from_checkpoint"]
        values = (f(change[k],4) for k in ("beta_rmse","rel_D","ari","brier","fixed","covariance"))
        lines.append(f'| {r["rep"]+1} | {NAMES[r["method"]]} | '+" | ".join(values)+" |")
    if out["missing"]:
        lines += ["",f'{len(out["missing"])} 项记录仍待完成。']
    (ROOT/"report.md").write_text("\n".join(lines)+"\n")


def main():
    config = read(CONFIG)
    digest = hashlib.sha256(CONFIG.read_bytes()).hexdigest()
    methods = config["methods"]
    reps = config["replicates"]
    comparisons, cold, curvature, missing = [], [], [], []
    jobs = [(rep,method) for rep in reps for method in [*methods,"curvature"]]
    jobs += [(config["cold_demo"]["replicate"],"cold_joint")]
    for rep,method in jobs:
        path = ROOT/f"{method}-{rep:02d}.json"
        if not path.is_file():
            missing.append(path.name)
            continue
        row = read(path)
        assert row["protocol_sha256"]==digest
        source = BASE/f"pxsquare-{rep:02d}.json"
        assert row["checkpoint_sha256"]==hashlib.sha256(source.read_bytes()).hexdigest()
        if method=="curvature":
            if "error" in row:
                curvature.append(row)
                continue
            keep = ("order","eigen_min","eigen_max","negative_eigenvalues","beta_loading_operator",
                    "beta_loading_frobenius","loading_min_conditional","loading_min_profiled_beta")
            essential = [dict({k:x[k] for k in keep},
                              max_fd=max(a["hessian_max"] for a in x["finite_difference"]["directions"]))
                         for x in row["information"]]
            curvature.append(dict(rep=rep,information=essential))
        elif method=="cold_joint":
            cold.append(one(row))
        else:
            comparisons.append(one(row))
    method_counts = {m:dict(finished=sum(r["method"]==m for r in comparisons),
                            reached=sum(r["method"]==m and r["reached"] for r in comparisons),
                            reached_at_end=sum(r["method"]==m and r.get("final_accuracy",False)
                                               for r in comparisons),
                            certified=sum(r["method"]==m and r["certified"] for r in comparisons))
                     for m in methods}
    probes,terminal_probes = [],[]
    for rep in reps:
        path = ROOT/f"posthoc-cross-{rep:02d}.json"
        if path.is_file():
            probe = read(path)
            assert probe["protocol_sha256"]==digest
            probes.append(probe)
        path = ROOT/f"posthoc-terminal-{rep:02d}.json"
        if path.is_file():
            probe = read(path)
            assert probe["protocol_sha256"]==digest
            terminal_probes.append(probe)
    out = dict(expected=len(reps)*len(methods),protocol_sha256=digest,comparisons=comparisons,
               cold=cold,curvature=curvature,missing=missing,method_counts=method_counts,
               cross_probe=probes,terminal_probe=terminal_probes)
    atomic_json(ROOT/"summary.json",out)
    render(out)
    print(json.dumps(dict(comparisons=len(comparisons),curvature=len(curvature),cold=len(cold),
                          missing=missing),ensure_ascii=False))


if __name__=="__main__":
    main()
