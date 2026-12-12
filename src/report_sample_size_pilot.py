"""Summarize every prespecified dataset, including failed and incomplete fits."""
from datetime import datetime
import json
from pathlib import Path
from statistics import mean, median, stdev

from sample_size_pilot import ROOT, read_pilot
from study import atomic_json
from validate_fixed_endpoint import read

GIB = 1024**3
METRICS = dict(ari="ARI", rel_D="相对满秩真值的协方差误差", target_dist="相对 PCA 目标的协方差误差",
               beta_rmse="固定效应 RMSE", pi_rmse="混合比例 RMSE", subspace="主成分子空间误差")


def show(value, digits=4):
    return "—" if value is None else f"{value:.{digits}f}"


def dist(values):
    values = [v for v in values if v is not None]
    return dict(n=len(values), mean=mean(values), sd=stdev(values) if len(values)>1 else None,
                minimum=min(values), maximum=max(values)) if values else None


def timing_events(path):
    start, samples = None, []
    if path.is_file():
        for line in path.read_text().splitlines():
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if row.get("event") == "attempt_start":
                start = datetime.fromisoformat(row["utc"]).timestamp()
                samples = []
            elif start is not None:
                samples.append((start + row["elapsed"], row))
    return samples


def collect(pilot):
    cases = []
    for n, repetitions in pilot["repeats"].items():
        for rep in range(1,repetitions+1):
            directory = ROOT/f"n{n}"/f"rep-{rep:02d}"
            result, failure = directory/"result.json", directory/"failure.json"
            samples = timing_events(directory/"resources.jsonl")
            row = dict(n=int(n), rep=rep, directory=str(directory),
                       status="pending" if not samples else "incomplete")
            if result.is_file():
                item = read(result)
                q = item["chains"]["full"][-1]["q"]
                run = item["run"]
                phases = {p["name"]: p["wall_seconds"] for p in item["profile"]["phases"]}
                profile = dict(item["profile"], phases_seconds=phases,
                               host_cpu_percent=mean(s["host_cpu_percent"] for t,s in samples[1:]) if len(samples)>1 else None,
                               px_seconds=run["starting"]["time"], newton_seconds=run["joint"]["time"],
                               px_training_seconds=run["starting"]["training_seconds"],
                               px_pair_check_seconds=run["starting"]["pair_check_seconds"])
                row.update(status="complete", metrics={k:item["learned"][k] for k in METRICS},
                           held_out=item["learned"]["test"], oracle=item["oracle"],
                           certificate=item["certificate"], likelihood=item["likelihood"],
                           information=item["information"],
                           covariance_step=item["deterministic"]["maps"][-1]["step"]["covariance"],
                           q=q, px_stop=run["starting"]["status"], newton_stop=run["joint"]["status"],
                           profile=profile, audit_sections=item["audit_sections"])
            elif failure.is_file():
                item = read(failure)
                row.update(status="error", error=item["error"], profile=item["profile"])
            elif samples:
                latest = samples[-1][1]
                row.update(last_stage=latest["stage"], sampled=latest)
            cases.append(row)
    return cases


def line_metrics(x):
    return [show(x.get(k)) for k in METRICS]


def render(cases, groups, benchmark):
    lines = ["# 独立个体数量 pilot", "",
             "每次重复使用独立种子。仅改变 n，固定主实验的正定真协方差、交叉分组、其他维度和真实生成参数。",
             "估计、阶段切换、计算预算和认证直接调用冻结实现。Oracle 使用相同标签和留出集，分别给出满秩与秩 4 真值参数的预测表现。",
             "历史 n=400 行是主实验参考，比较未配对。Pilot 重复数有限，n=5000 的单次记录用于计算可行性。", "",
             "| n | 完成 / 计划 | 通过认证 | ARI | 协方差误差 | PCA 目标误差 | 固定效应 RMSE | 混合比例 RMSE | 子空间误差 | 满秩 Oracle ARI | 秩 4 Oracle ARI |",
             "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for k,g in groups.items():
        means = [show((g["metrics"].get(m) or {}).get("mean")) for m in METRICS]
        oracles = [show((g.get(m) or {}).get("mean")) for m in ("oracle_full_ari","oracle_pca_ari")]
        lines.append(f'| {k} | {g["finished"]}/{g["planned"]} | {g["certified"]} | '+" | ".join(means+oracles)+" |")
    lines.extend(["", "表中为均值，逐组标准差和范围见 `summary.json`。子空间误差为同一标签对齐后的主投影矩阵距离，按 √(2r) 归一化并跨类平均。", "",
                  "## 逐拟合统计结果", "",
                  "| n | 重复 | ARI | 协方差误差 | PCA 目标误差 | 固定效应 RMSE | 混合比例 RMSE | 子空间误差 | 留出 ARI | 状态 |",
                  "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|"])
    for c in cases:
        prefix = f'| {c["n"]} | {c["rep"]} | '
        if c["status"] != "complete":
            lines.append(prefix + "— | " * 7 + c["status"] + " |")
            continue
        certified = "通过" if c["certificate"]["certified"] else "未通过"
        lines.append(prefix+" | ".join([*line_metrics(c["metrics"]),show(c["held_out"]["ari"]),certified])+" |")
    lines.extend(["", "## Oracle 表现", "",
                  "| n | 重复 | 规则 | 训练 ARI | 训练准确率 | 训练 Brier | 留出 ARI | 留出准确率 | 留出 Brier | 独立积分平均概率差（训练） |",
                  "|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|"])
    for c in cases:
        for key,o in c.get("oracle",{}).items():
            tr,te = o["train"],o["test"]
            cols = [show(r[m]) for r in (tr,te) for m in ("ari","accuracy","brier")]
            lines.append(f'| {c["n"]} | {c["rep"]} | {key} | '+" | ".join(cols+[show(tr["qmc_mae"])])+" |")
    lines.extend(["", "## 认证和算法停止", "",
                  "| n | 重复 | GH / RQMC 最大差 (nats) | 可识别得分残差 | 信息下界 | 确定性协方差位移 | 局部参照差 | R-hat | ESS | MCSE | PX / Newton 停止原因 | 未通过项 |",
                  "|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---|---|"])
    for c in cases:
        if c["status"] != "complete":
            continue
        a,q,cert = c["likelihood"],c["q"],c["certificate"]
        high = a["hermite"][-1]["ll"]
        gh = abs(a["hermite"][-2]["ll"]-high)
        mc = max(abs(x["ll"]-high) for x in a["rqmc"][-2:])
        checks = ", ".join(k for k,v in cert["criteria"].items() if not v) or "—"
        cols = [show(cert["invariant_score"],6),show(c["information"]["lower"],6),
                show(c["covariance_step"],6),show(cert["conservative_gap"]),show(q["rhat"]),
                show(q["ess"],0),show(q["mcse"],6),f'{c["px_stop"]} / {c["newton_stop"]}',checks]
        lines.append(f'| {c["n"]} | {c["rep"]} | {show(gh)} / {show(mc)} | '+" | ".join(cols)+" |")
    lines.extend(["", "## 计算开销", "",
                  "| n | 重复 | 总墙钟秒 | CPU 秒 | CPU 利用率（单核 = 100%） | 主机 CPU 平均利用率 | Peak RSS (GiB) | PX 秒 | 联合 Newton 秒 | 认证秒 | Assessment + Oracle 秒 |",
                  "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"])
    for c in cases:
        if c["status"] != "complete":
            continue
        p = c["profile"]
        s = p["phases_seconds"]
        measures = (p["wall_seconds"],p["cpu_seconds"],p["core_utilization_percent"],p["host_cpu_percent"],p["peak_rss_bytes"]/GIB,
                    p["px_seconds"],p["newton_seconds"],s.get("frozen_certificate"),
                    sum(s.get(k,0) for k in ("learned_assessment","oracle_full","oracle_pca")))
        lines.append(f'| {c["n"]} | {c["rep"]} | '+" | ".join(show(x,2) for x in measures)+" |")
    lines.extend(["", "Peak RSS 来自每个独立进程的操作系统高水位。每秒采样、认证子阶段计时和完整迭代日志位于各重复目录。",
                  "总墙钟包含模拟、优化、认证、Assessment 和 Oracle，恢复的尝试应结合原始资源日志阅读。"])
    if benchmark:
        lines.extend(["", "## 保持精度的计算基准", "",
                      "固定 n=1000 数据、存档参数与节点。以下用时只衡量指定数值内核。",
                      "输入和输出精度核验见 `kernel-benchmark.json`。专用基准在 pilot 拟合结束后运行。", "",
                      "| 内核 | 方案 | 墙钟秒（中位数） | 峰值 RSS (GiB) | 最大绝对似然差 | 最大绝对得分差 |",
                      "|---|---|---:|---:|---:|---:|"])
        for x in benchmark["kernels"]:
            wall = f'{x["wall_median"]:.2e}' if x["wall_median"] < .001 else show(x["wall_median"],3)
            lines.append(f'| {x["family"]} | {x["variant"]} | {wall} | '
                         f'{show(x["peak_rss_bytes"]/GIB,3)} | {x["ll_error"]:.2e} | {x["score_error"]:.2e} |')
        lines.extend(["", "| 固定批次工作进程 | 墙钟秒 | 加速比 | 并行效率 | 进程总 CPU 秒 | 峰值进程 RSS 同时和 (GiB，采样) |",
                      "|---:|---:|---:|---:|---:|---:|"])
        for x in benchmark["parallel"]:
            lines.append(f'| {x["workers"]} | {show(x["elapsed"],2)} | {show(x["speedup"],2)} | '
                         f'{x["efficiency"]:.1%} | {show(x["task_cpu_seconds"],2)} | {show(x["peak_total_rss_bytes"]/GIB,3)} |')
        lines.extend(["", "缓存命中时间不含首次求积。并行效率使用六个固定 GH7 任务的加速比除以工作进程数，批次包含子进程启动。RSS 相加可能重复计算共享页面。",
                      "内核基准中的替代实现仅用于验证候选工程改进，pilot 使用冻结实现。"])
    (ROOT/"report.md").write_text("\n".join(lines)+"\n")


def main():
    pilot = read_pilot()
    cases = collect(pilot)
    learned, oracles = [], []
    for i in range(50):
        learned.append(read(Path(f"results/fixed-endpoint/hybrid-{i:02d}.json")))
        oracles.append(read(Path(f"results/runs/main-{i:02d}-mcem.json")))
    groups = {"400（历史）":dict(finished=50, planned=50, certified=sum(x["certificate"]["certified"] for x in learned),
                               metrics={k:dist([x["recovery"][k] for x in learned]) for k in METRICS},
                               oracle_full_ari=dist([x["oracle_full"]["ari"] for x in oracles]),
                               oracle_pca_ari=dist([x["oracle_rank"]["ari"] for x in oracles]))}
    for n, planned in pilot["repeats"].items():
        group = [c for c in cases if c["n"]==int(n) and c["status"]=="complete"]
        groups[n] = dict(finished=len(group), planned=planned, certified=sum(c["certificate"]["certified"] for c in group),
                         metrics={m:dist([c["metrics"][m] for c in group]) for m in METRICS},
                         **{f"oracle_{m}_ari":dist([c["oracle"][m]["train"]["ari"] for c in group]) for m in ("full","pca")},
                         wall_median_seconds=median(c["profile"]["wall_seconds"] for c in group) if group else None)
    file = ROOT/"kernel-benchmark.json"
    bench = read(file) if file.is_file() else None
    atomic_json(ROOT/"summary.json",dict(groups=groups,cases=cases,benchmark=bench))
    render(cases,groups,bench)
    print(f'{sum(c["status"]=="complete" for c in cases)}/{len(cases)} pilot fits completed.',flush=True)


if __name__ == "__main__":
    main()
