"""First-ten validation summaries, matched contrasts and the rollout rule."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json

import numpy as np
from scipy.stats import t

from adaptive_mcem import fitted
from convergence_reference import cov_change, residuals
from guarded_validation import CONFIG, ROOT, Precision, history, tasks
from model import simulate
from study import atomic_json

NAMES = {"mcem":"MCEM", "pxmcem":"PX-MCEM", "pxsquare":"Guarded PX + SQUAREM",
         "pxsquare_no_observed":"PX + SQUAREM, no observed safeguard"}
METRICS = ("train_ll","ari","brier","fixed","covariance","beta_rmse","pi_rmse",
           "rel_D","target_dist","longitudinal","subspace","test.ari","test.brier",
           "test.fixed","test.covariance","test_logscore")


def read(path):
    return json.loads(path.read_text())


def scalar(obj,key):
    for field in key.split("."):
        obj = obj.get(field) if obj is not None else None
    return obj


def describe(values):
    if not values:
        return None
    mean = float(np.mean(values))
    n = len(values)
    half = float(t.ppf(.975,n-1)*np.std(values,ddof=1)/np.sqrt(n)) if n>1 else None
    return dict(n=n,mean=mean,ci95=[mean-half,mean+half] if half is not None else None,
                positive=sum(v>0 for v in values),negative=sum(v<0 for v in values))


def monitored(run):
    reason = run.get("status",run.get("run",{}).get("status"))
    if "error" in run:
        return dict(rep=run["rep"],method=run["method"],reason=reason,error=run["error"],
                    seconds=run.get("total_time"),certified=False)
    a = run["run"]
    tail = a["trajectory"][-3:]
    accepted = [v for v in a["attempts"] if v["route"]]
    last = accepted[-1] if accepted else None
    attempted = a["attempts"][-1] if a["attempts"] else None
    gain_stats = last["diagnostics"]["q_gain"] if last else {}
    terminal = list(run["chains"][-1]["rows"].values())
    h = run["endpoint"]["hermite"][-1]
    q = run["endpoint"]["rqmc"][-2:]
    ll_values = [x["ll"] for x in q+[h]]
    p, ref = fitted(run["p"]), fitted(run["reference_p"])
    obs = [row for x in a["trajectory"] for row in x["sq"]]
    return dict(rep=run["rep"],method=run["method"],reason=reason,iterations=len(a["trajectory"]),
                attempts=len(a["attempts"]),n_subject_sweeps=a["sample_count"],
                seconds=run["total_time"],optimization_seconds=a["time"],
                guard_seconds=a["pair_check_seconds"],
                q_rhat=gain_stats.get("rhat"),q_bulk_ess=gain_stats.get("ess"),
                q_mcse_nats=last["mcse"] if last else None,
                q_recent_bounds=[abs(x["q_gain"])+x["critical"]*x["mcse"] for x in accepted[-3:]],
                mstep_residual=last["residual"] if last else None,
                terminal_rhat=max((x["rhat"] for x in terminal if x["rhat"] is not None),default=None),
                terminal_ess=min((x["ess"] for x in terminal if x["ess"] is not None),default=None),
                terminal_mcse=max((x["mcse"] for x in terminal),default=None),
                recent_covariance=[x["cov_change"] for x in tail],
                audited_ll=h["ll"],stationarity=h["invariant"],horizontal=h["horizontal_per_visit"],
                min_pi=h["min_pi"],min_loading_sv=h["min_loading_sv"],
                hermite_order=h["order"],rqmc_powers=[x["power"] for x in q],
                endpoint_integral_span=max(ll_values)-min(ll_values),
                endpoint_integral_range=[min(ll_values),max(ll_values)],
                endpoint_hermite_change=abs(h["ll"]-run["endpoint"]["hermite"][-2]["ll"]),
                endpoint_rqmc_max_difference=max(abs(x["ll"]-h["ll"]) for x in q),
                endpoint_rqmc_min_ess=min(x["ess_min"] for x in q),
                covariance_change_to_reference=cov_change(p,ref),
                fixed_effect_change_to_reference=float(np.linalg.norm(p.beta-ref.beta,axis=1).max()),
                mixing_change_to_reference=float(np.max(np.abs(p.pi-ref.pi))),
                max_reference_fd_error=max((max(x["moving_gradient_error"]) for x in
                    run["reference_trace"] if "moving_gradient_error" in x),default=None),
                confirmed_decreases=sum(x["numerical_move"]["confirmed_decrease"] for x in a["trajectory"]),
                unresolved_moves=sum(not x["numerical_move"]["precision"] for x in a["trajectory"]),
                observed_rescues=sum(x["route"]=="observed guard" for x in a["attempts"]),
                rescues_shadow=sum(bool(x["observed_guard"]) and x["observed_guard"][-1]["accepted"]
                                   and x["route"] is None for x in a["attempts"]),
                extrapolations=sum(x.get("accepted",False) for x in obs),
                skipped_extrapolations=sum(not x["sq"] for x in a["trajectory"][1::2])
                    if run["method"].startswith("pxsquare") else None,
                unchecked_extrapolations=sum(x.get("accepted",False) and not x["extrapolation_guard"] for x in obs),
                rejected_extrapolations=sum(not x.get("accepted",False) for x in obs),
                min_auxiliary_eigenvalue=min((min(min(z) for z in x["psi_eig"])
                                              for x in a["attempts"]),default=None),
                max_mstep_residual=max((x["residual"] for x in a["attempts"]),default=None),
                attempt_last=dict({k:attempted[k] for k in ("q_gain","mcse","q_lower","q_upper",
                    "draws_per_chain","residual","observed_guard","route")},
                    q_diagnostics=attempted["diagnostics"]["q_gain"]) if attempted else None,
                draws_last=last["draws_per_chain"] if last else None,
                **run["diagnosis"])


def failures(row,cfg):
    if row.get("error"):
        return ["执行错误"]
    lim = cfg["thresholds"]
    fail = []
    if len(row["recent_covariance"])!=lim["stable_updates"] or max(
            row["recent_covariance"],default=float("inf"))>=lim["recent_covariance_change"]:
        fail.append("最近协方差窗口超限")
    if row["stationarity"]>=lim["legacy_score"]:
        fail.append("末端得分超限")
    if row["q_recent_bounds"] and max(row["q_recent_bounds"])>=400*lim["recent_q_gain_per_subject"]:
        fail.append("最近 Q 增益置信界超限")
    if row["q_rhat"] is None or row["q_rhat"]>lim["rhat"]:
        fail.append("Q 增益 R-hat 超限")
    if row["q_bulk_ess"] is None or row["q_bulk_ess"]<lim["bulk_ess"]:
        fail.append("Q 增益 ESS 不足")
    if row["q_mcse_nats"] is None or row["q_mcse_nats"]>400*lim["q_mcse_per_subject"]:
        fail.append("Q 增益 MCSE 超限")
    if row["mstep_residual"] is not None and row["mstep_residual"]>lim["m_step_score_per_visit"]:
        fail.append("已接受 M 步超限")
    if row["terminal_rhat"] is None or row["terminal_rhat"]>lim["rhat"]:
        fail.append("独立末端 R-hat 超限")
    if row["terminal_ess"] is None or row["terminal_ess"]<lim["bulk_ess"]:
        fail.append("独立末端 ESS 不足")
    if not row["numerical"]:
        fail.append("高阶积分不一致")
    if not row["moves_ok"]:
        fail.append("接受步审计未通过")
    if not row["reference_stationary"]:
        fail.append("局部参照得分超限")
    if row["conservative_reference_gap"]>400*lim["reference_gap_per_subject"]:
        fail.append("保守参照差超限")
    return fail


def contrasts(ablated):
    crosses = [("PX","mcem","pxmcem"),("SQUAREM","pxmcem","pxsquare"),
               ("observed safeguard","pxsquare_no_observed","pxsquare")]
    groups = {}
    for r in ablated:
        groups.setdefault(r["rep"],{})[r["method"]] = r
    results = []
    for rep,group in groups.items():
        for name,left,right in crosses:
            if any(m not in group or group[m].get("error") for m in (left,right)):
                continue
            a,b = group[left],group[right]
            ca,cb = a["recent_covariance"],b["recent_covariance"]
            la,ha = a["endpoint_integral_range"]
            lb,hb = b["endpoint_integral_range"]
            results.append(dict(rep=rep,component=name,baseline=left,variant=right,
                                likelihood=b["audited_ll"]-a["audited_ll"],
                                empirical_integral_interval=[lb-ha,hb-la],
                                covariance=max(cb)-max(ca) if ca and cb else None,
                                fewer_decreases=a["confirmed_decreases"]-b["confirmed_decreases"]))
    return results


def time_to_common(rep,cfg,rows):
    """Common cutoff on likelihood and score, independently verified on stored iterates."""
    if len(rows)!=1+len(cfg["ablation_arms"]) or any("error" in row for row in rows):
        return None
    arch = history(rep,"main")
    opts = arch["settings"].copy()
    opts.pop("K")
    opts.pop("r")
    d,_,_ = simulate(arch["seeds"]["data"],**opts)
    policy = Precision(d,cfg)
    good = [max(x["ll"] for x in [r["reference"]["hermite"][-1],*r["reference"]["rqmc"][-2:]])
            for r in rows if r["reference"]["trusted"] and r["diagnosis"]["reference_stationary"]]
    if not good:
        return None
    cutoff = max(good)-d.n*cfg["thresholds"]["reference_gap_per_subject"]
    output = []
    for row in rows:
        candidate = None
        for x in row["run"]["trajectory"]:
            if x["ll"]<cutoff-cfg["audit"]["hermite_agreement"]*4 or x["score"]["invariant"]>.006:
                continue
            p = fitted(x["p"])
            v = policy.hermite(p,7,True)
            s = residuals(d,p,v)["invariant"]
            if v["ll"]<cutoff-.15 or s>=cfg["thresholds"]["legacy_score"]:
                continue
            v9 = policy.hermite(p,9,True)
            if v9["ll"]<cutoff or abs(v9["ll"]-v["ll"])>cfg["audit"]["hermite_agreement"]:
                continue
            audit = policy.endpoint(p,row["seed"]+500309+x["iteration"])
            scores = [audit["hermite"][-1],*audit["rqmc"][-2:]]
            if (audit["trusted"] and min(a["ll"] for a in scores)>=cutoff
                    and max(a["invariant"] for a in scores)<cfg["thresholds"]["legacy_score"]):
                candidate = dict(iteration=x["iteration"],seconds=x["elapsed"],ll=v9["ll"],
                                 stationarity=s,endpoint=audit)
                break
        output.append(dict(method=row["method"],first=candidate))
    return dict(rep=rep,target=cutoff,reference_upper=max(good),comparisons=output)


def plot_comparisons(raw,report):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    palette = dict(mcem="#0072b2",pxmcem="#009e73",pxsquare="#d55e00",
                   pxsquare_no_observed="#7d5681")
    fig,axes = plt.subplots(2,2,figsize=(10,6.5),sharey="row",layout="constrained")
    for j,c in enumerate(report["matched_accuracy"]):
        rep,cutoff = c["rep"],c["target"]
        target,covariance = axes[:,j]
        target.set_title(f"Dataset {rep+1}")
        target.axhline(0,color="0.35",linestyle=":",linewidth=1)
        covariance.axhline(.015,color="0.35",linestyle=":",linewidth=1)
        for method in NAMES:
            row = raw.get((rep,method))
            if row is None or "error" in row:
                continue
            trail = row["run"]["trajectory"]
            minute = [x["elapsed"]/60 for x in trail]
            target.plot(minute,[x["ll"]-cutoff for x in trail],label=NAMES[method],
                        color=palette[method],linewidth=1.5)
            covariance.plot(minute,[x["cov_change"] for x in trail],color=palette[method],
                            linewidth=1.3)
            covariance.set_yscale("log")
            first = next(x["first"] for x in c["comparisons"] if x["method"]==method)
            if first:
                target.scatter(first["seconds"]/60,first["ll"]-cutoff,
                               s=23,color=palette[method],zorder=3)
        target.set_ylim(bottom=-20)
        covariance.set_xlabel("Fit time (minutes)")
    axes[0,0].set_ylabel("Likelihood minus target (nats)")
    axes[1,0].set_ylabel("Relative covariance displacement")
    axes[0,1].legend(fontsize=8,loc="lower right",frameon=False)
    if len(report["matched_accuracy"])==2:
        fig.savefig(ROOT/"matched-trajectories.png",dpi=180)
    plt.close(fig)


def render(report):
    P = report["primary"]
    lines = ["# 前十组数据的收敛验证", "",
             "主验证使用原数据、原测试集和原起点 0。第 1、2 组数据曾用于探索性验证。",
             "数值参照由各终点出发进行局部优化，认证结论限于其吸引域。",
             "", "## 全部主运行", "",
             "| 数据集 | 经独立积分的似然 | 得分残差 | 最近三步协方差变动最大值 | 末端 R-hat | 末端最小 bulk ESS | 全数据 MCSE | 秒 | 终止原因 | 认证 |",
             "|---:|---:|---:|---:|---:|---:|---:|---:|---|---|"]
    def f(v,d=4):
        return "—" if v is None else f"{v:.{d}f}"
    for r in P:
        m = max(r.get("recent_covariance",[]),default=None)
        lines.append(f'| {r["rep"]+1} | {f(r.get("audited_ll"),3)} | {f(r.get("stationarity"),6)}'
             f' | {f(m,5)} | {f(r.get("terminal_rhat"))} | {f(r.get("terminal_ess"),0)}'
             f' | {f(r.get("q_mcse_nats"))} | {f(r.get("seconds"),1)} | {r["reason"]}'
             f' | {"通过" if r["certified"] else "未通过"} |')
    lines += ["","末端 R-hat 和 ESS 为独立诊断链所监测统计量的最差值。全数据 MCSE 单位为 nats。"
              "预算耗尽、未确认上升和计算错误均未通过认证。",
              "","### 逐拟合精度与数值参照","",
              "| 数据集 | 方法 | Q 增益 R-hat | Q 增益 ESS | Q 增益 MCSE（nats） | 末端最大 MCSE | M 步残差 | 积分跨度（nats） | 保守参照差（nats） |",
              "|---:|---|---:|---:|---:|---:|---:|---:|---:|"]
    all_fits = P + [r for r in report["ablation_fits"] if r["method"]!="pxsquare"]
    for r in all_fits:
        lines.append(f'| {r["rep"]+1} | {NAMES[r["method"]]} | {f(r.get("q_rhat"))} | '
            f'{f(r.get("q_bulk_ess"),0)} | {f(r.get("q_mcse_nats"))} | '
            f'{f(r.get("terminal_mcse"),5)} | {f(r.get("mstep_residual"),8)} | '
            f'{f(r.get("endpoint_integral_span"),3)} | {f(r.get("conservative_reference_gap"),3)} |')
    lines += ["","末端最大 MCSE 跨多个不同量纲的监测量。逐统计量的数值及单位见单次拟合记录和推导。"
              "积分跨度为终点的最高阶使用值间的极差。保守参照差从参照积分的最大值减去终点积分的最小值。",
              "","## 与旧算法的配对比较","",
              "| 指标（新减旧） | 配对数 | 均值 | 95% t 区间 | 正差/负差 |",
              "|---|---:|---:|---|---|"]
    for key,v in report["paired"].items():
        if v is None:
            continue
        interval=", ".join(f(z) for z in v["ci95"]) if v["ci95"] else "—"
        lines.append(f'| {key} | {v["n"]} | {f(v["mean"])} | {interval} | '
                     f'{v["positive"]}/{v["negative"]} |')
    lines += ["","Brier、参数 RMSE 和协方差距离越低越好。ARI、固定效应分组和协方差分组正确率越高越好。"
                  "所有产出估计的拟合都进入配对比较，包括未认证的拟合。区间描述配对差异。",
              "","### 逐数据集恢复指标（旧 → 新）","",
              "| 数据集 | 似然 | β RMSE | 相对协方差误差 | ARI | Brier | 固定效应分组 | 协方差分组 |",
              "|---:|---|---|---|---|---|---|---|"]
    recovery_columns = ("train_ll","beta_rmse","rel_D","ari","brier","fixed","covariance")
    for r in report["paired_levels"]:
        vals = [f'{f(r["old"][k],2 if k=="train_ll" else 4)} → '
                f'{f(r["new"][k],2 if k=="train_ll" else 4)}' for k in recovery_columns]
        lines.append(f'| {r["rep"]+1} | '+" | ".join(vals)+" |")
    lines += ["","| 数据集 | 旧起点 0 拟合秒 | 新拟合秒 | 新拟合及独立终点诊断秒 | 旧终止原因 |",
              "|---:|---:|---:|---:|---|"]
    for r in report["paired_levels"]:
        lines.append(f'| {r["rep"]+1} | {f(r["old_start_runtime"],1)} | '
                     f'{f(r["new_fit_runtime"],1)} | {f(r["new_total_runtime"],1)} | {r["old_status"]} |')
    lines.append("\n旧耗时来自原运行环境。这里对照获得估计的成本。等精度运行成本见配对消融。")
    lines += [
              "","## 配对消融","",
              "| 数据集 | 方法 | 似然 | 得分残差 | 协方差变动最大值 | 末端 R-hat | 末端 ESS | 迭代 | 秒 | 救援 | 外推接受 / 拒绝 | 已确认下降 | 终止 | 认证 |",
              "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|"]
    for r in report["ablation_fits"]:
        m = max(r.get("recent_covariance",[]),default=None)
        lines.append(f'| {r["rep"]+1} | {NAMES[r["method"]]} | {f(r.get("audited_ll"),2)} | '
            f'{f(r.get("stationarity"),6)} | {f(m,5)} | {f(r.get("terminal_rhat"))} | '
            f'{f(r.get("terminal_ess"),0)} | {r.get("iterations","—")} | {f(r.get("seconds"),1)} | '
            f'{r.get("observed_rescues","—")} | {r.get("extrapolations","—")} / '
            f'{r.get("rejected_extrapolations","—")} | '
            f'{r.get("confirmed_decreases","—")} | {r["reason"]} | {"通过" if r["certified"] else "未通过"} |')
    lines += ["","| 数据集 | 方法 | 每受试者 Gibbs/MH sweep | 拟合秒 | 数值接受检查秒 | 因关闭保护而未接受的救援候选 |",
              "|---:|---|---:|---:|---:|---:|"]
    for r in report["ablation_fits"]:
        if "error" in r:
            continue
        lines.append(f'| {r["rep"]+1} | {NAMES[r["method"]]} | {r["n_subject_sweeps"]//400} | '
                     f'{f(r["optimization_seconds"],1)} | {f(r["guard_seconds"],1)} | {r["rescues_shadow"]} |')
    lines += ["","普通 MCEM → PX-MCEM 保留 safeguard。PX-MCEM → guarded PX + SQUAREM 只增加外推。"
              "去掉 observed safeguard 时，移除基础步的似然救援和外推的似然保护。"
              "差异对应指定的加入顺序，交互作用仍然可能存在。无保护组的实际用时包括影子审计。",
              "","| 数据集 | 加入的机制 | 终点似然差 | 跨积分规则的经验差值范围 | 已确认下降次数减少 |",
              "|---:|---|---:|---:|---:|"]
    for row in report["contrasts"]:
        lo,hi = row["empirical_integral_interval"]
        lines.append(f'| {row["rep"]+1} | {row["component"]} | {f(row["likelihood"],3)} | '
                     f'[{f(lo,3)}, {f(hi,3)}] | {row["fewer_decreases"]} |')
    lines.append("\n外推因计算步长不超过 1.10 而跳过的轮次记录在 JSON 的 skipped_extrapolations 中。"
                 "已确认下降依照数值审计的精度和误差界计数。")
    lines += ["","### 共同精度目标的用时","",
              "| 数据集 | 共同核验似然目标 | 方法 | 首次核验达标迭代 | 拟合累计秒 |",
              "|---:|---:|---|---:|---:|"]
    for c in report["matched_accuracy"]:
        for w in c["comparisons"]:
            v=w["first"]
            lines.append(f'| {c["rep"]+1} | {f(c["target"],3)} | {NAMES[w["method"]]} | '
                         f'{v["iteration"] if v else "未核验达标"} | {f(v["seconds"],1) if v else "—"} |')
    lines += ["","每组目标为共同的可信数值参照上界减去 2 nats。先用低阶轨迹筛查，再以独立积分核验候选及得分残差。"
                  "用时是保存的拟合累计墙钟时间，含并行资源争用。未达共同目标的拟合不用于等精度提速结论。",
              "","## 扩展决定",""]
    if len(report["matched_accuracy"])==2:
        lines[-2:-2] = ["[查看配对轨迹图](matched-trajectories.png)。似然曲线近似来自 GH5，"
                        "圆点标出用独立更高阶积分核验的首次越过。", ""]
    lines[-2:-2] = ["通过认证的终点总耗时见消融表。共同目标用时依据相同似然与得分精度，"
                     "稳定性和链诊断另见认证列。局部参照上界取消融各臂可信参照中的最大值，"
                     "因此起点相同但落入不同吸引域的方法也会接受同一个比较目标。", ""]
    gate=report["rollout"]
    lines.append(f'主验证 **{gate["certified"]}/{gate["planned"]}** 认证通过。'
        f'预先设定的扩展条件为至少 {gate["minimum"]} 组通过，所有终点比较的积分精度通过，'
        f'且所有接受步的独立积分审计一致。扩展条件{"满足" if gate["authorized"] else "未满足"}。')
    reason=report["stops"]
    if reason:
        lines.append("\n主运行终止计数为 "+"、".join(f"{k} {v} 次" for k,v in reason.items())+"。")
    lines.extend(["","### 未通过的诊断项","",
                  "| 数据集 | 终止原因 | 核验到的限制 | 最后尝试每链样本数 | 最后尝试 Q 置信下界 | 到参照的相对协方差变动 |",
                  "|---:|---|---|---:|---:|---:|"])
    for r in P:
        if r["certified"]:
            continue
        a = r.get("attempt_last") or {}
        lines.append(f'| {r["rep"]+1} | {r["reason"]} | '
                     f'{"、".join(r["failed_checks"]) or "见终止原因"} | '
                     f'{a.get("draws_per_chain","—")} | {f(a.get("q_lower"))} | '
                     f'{f(r.get("covariance_change_to_reference"),4)} |')
    if report["missing"]:
        lines.append(f'\n另有 {len(report["missing"])} 项结果待写入，统计会随完成结果刷新。')
    if report["block_diagnostics"]:
        lines.extend(["","### 未认证终点的事后参数块诊断","",
            "| 数据集 | 最大协方差相对位移 | 固定效应单块增益 | 权重单块增益 | 协方差单块增益 | 联合增益 | GH7/9 最大差（nats） |",
            "|---:|---:|---:|---:|---:|---:|---:|"])
        for r in report["block_diagnostics"]:
            g7 = r["conditional_path"]["7"]["gains"]
            g9 = r["conditional_path"]["9"]["gains"]
            diff = max(abs(g9[k]-g7[k]) for k in g9)
            lines.append(f'| {r["rep"]+1} | {f(r["covariance_movement"])} | '
                         f'{f(g9["fixed"],3)} | {f(g9["mixing"],3)} | {f(g9["covariance"],3)} | '
                         f'{f(g9["all"],3)} | {f(diff,3)} |')
        lines.append("\n从同一未认证终点分别替换参照参数块。单块增益允许为负并受到参数块耦合影响。"
                     "探针用来定位剩余优化方向，不进入认证，也不改变任何一次拟合的终点。")
        lines.extend(["","| 数据集 | 固定效应方向导数 | 权重方向导数 | 协方差载荷方向导数 |",
                      "|---:|---:|---:|---:|"])
        for r in report["block_diagnostics"]:
            grad = r["conditional_path"]["9"]["projected_score"]
            lines.append(f'| {r["rep"]+1} | {f(grad["fixed"],3)} | {f(grad["mixing"],3)} | '
                         f'{f(grad["covariance"],3)} |')
        lines.append("\n方向从终点指向数值参照，载荷取与终点对齐的 Procrustes 代表。"
                     "各列为不同长度的参照位移上的一阶似然变化，不能用这些数值比较单位范数方向的曲率。")
    if report["sampling_diagnostics"]:
        lines.extend(["","### 预算耗尽终点的事后抽样探针","",
            "| 数据集 | E 步 | 协方差变动 | GH 核验的似然增益 | 独立 Q 增益 | Q 增益 MCSE | M 步残差 |",
            "|---:|---|---:|---:|---:|---:|---:|"])
        for r in report["sampling_diagnostics"]:
            for x in [*r["mc"],r["deterministic"]]:
                method = (f'{x["draws_per_chain"]} 次每链' if "draws_per_chain" in x
                          else f'确定性 GH{x["hermite_order"]}')
                v = x.get("validation",{})
                gain = x["numerical_move"]["checks"][-1]["gain"]
                lines.append(f'| {r["rep"]+1} | {method} | {f(x["covariance_movement"])} | {f(gain,3)} | '
                             f'{f(v.get("mean"))} | {f(v.get("mcse"))} | {f(x["residual"],8)} |')
        lines.append("\n每种预算从同一个终点计算一次 PX 基础步。单次蒙特卡洛实现只作归因探针，"
                     "训练链前缀嵌套，Q 检查使用另一组固定长度的独立链。")
    (ROOT/"report.md").write_text("\n".join(lines)+"\n")


def build(cfg,match,workers):
    primary_tasks=tasks(cfg,"primary",None)
    ablation_tasks=tasks(cfg,"ablation",None)
    digest=hashlib.sha256(CONFIG.read_bytes()).hexdigest()
    raw={}
    old_starts={}
    missing=[]
    for rep,method,_ in primary_tasks+ablation_tasks:
        file=ROOT/f"{method}-{rep:02d}.json"
        if not file.exists():
            missing.append(file.name)
            continue
        row=read(file)
        if row["protocol_sha256"]!=digest:
            raise ValueError(f"Configuration hash mismatch: {file}")
        archived = history(rep,"main")
        assert row["init_seed"]==archived["starts"][cfg["start"]]["init_seed"]
        assert row["data_seed"]==archived["seeds"]["data"]
        raw[rep,method]=row
        old_starts[rep]=archived["starts"][cfg["start"]]
    P=[monitored(raw[r,m]) for r,m,_ in primary_tasks if (r,m) in raw]
    for row in P:
        row["failed_checks"] = failures(row,cfg)
    comparisons=[raw[r,m] for r,m,_ in primary_tasks if (r,m) in raw and "error" not in raw[r,m]]
    paired={}
    for key in METRICS:
        vals=[scalar(row["metrics"],key)-scalar(row["old"],key) for row in comparisons
              if scalar(row["metrics"],key) is not None and scalar(row["old"],key) is not None]
        paired[key]=describe(vals)
    paired_levels = [dict(rep=row["rep"],old={k:scalar(row["old"],k) for k in METRICS},
                          new={k:scalar(row["metrics"],k) for k in METRICS},
                          old_start_runtime=old_starts[row["rep"]]["runtime"],
                          old_status=old_starts[row["rep"]]["status"],
                          new_fit_runtime=row["run"]["time"],new_total_runtime=row["total_time"])
                     for row in comparisons]
    ablated=[]
    accuracy_jobs=[]
    for rep in cfg["ablation_replicates"]:
        picks=[raw[rep,m] for m in ["pxsquare",*cfg["ablation_arms"]] if (rep,m) in raw]
        ablated.extend(monitored(x) for x in picks)
        if match and len(picks)==4:
            accuracy_jobs.append((rep,cfg,picks))
    accuracy=[]
    outstanding=[]
    if accuracy_jobs:
        for task in accuracy_jobs:
            rep, _, picks = task
            cache = ROOT/f"matched-{rep:02d}.json"
            signature = [hashlib.sha256((ROOT/f'{r["method"]}-{rep:02d}.json').read_bytes()).hexdigest()
                         for r in picks]
            previous = read(cache) if cache.is_file() else {}
            if previous.get("inputs")==signature:
                if previous["comparison"] is not None:
                    accuracy.append(previous["comparison"])
            else:
                outstanding.append((cache,signature,task))
    if outstanding:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            records = [(cache,signature,pool.submit(time_to_common,*job))
                       for cache,signature,job in outstanding]
            for cache,signature,future in records:
                value = future.result()
                atomic_json(cache,dict(inputs=signature,comparison=value))
                if value is not None:
                    accuracy.append(value)
    accuracy.sort(key=lambda r:r["rep"])
    count=sum(x["certified"] for x in P)
    blocks=[]
    sampling=[]
    for row in P:
        path = ROOT/f'posthoc-blocks-{row["rep"]:02d}.json'
        if not row["certified"] and path.is_file():
            block = read(path)
            if block["protocol_sha256"]==digest:
                blocks.append(block)
        path = ROOT/f'posthoc-sampling-{row["rep"]:02d}.json'
        if not row["certified"] and path.is_file():
            probe = read(path)
            if probe["protocol_sha256"]==digest:
                sampling.append(probe)
    rollout=dict(certified=count,planned=len(primary_tasks),finished=len(P),
                 minimum=cfg["rollout"]["minimum_certified"],
                 numerical_ok=len(P)==len(primary_tasks) and all(x.get("numerical",False) for x in P),
                 moves_ok=len(P)==len(primary_tasks) and all(x.get("moves_ok",False) for x in P))
    rollout["authorized"]=(count>=rollout["minimum"] and rollout["numerical_ok"] and rollout["moves_ok"])
    out=dict(protocol=cfg["protocol"],protocol_sha256=digest,missing=missing,primary=P,paired=paired,
             paired_levels=paired_levels,
             ablation_fits=ablated,contrasts=contrasts(ablated),matched_accuracy=accuracy,rollout=rollout,
             block_diagnostics=blocks,sampling_diagnostics=sampling,
             stops=dict(Counter(x["reason"] for x in P)))
    atomic_json(ROOT/"summary.json",out)
    if match and len(accuracy)==2:
        plot_comparisons(raw,out)
    render(out)
    print(json.dumps(dict(rollout=rollout,primary_stops=out["stops"],pending=missing),ensure_ascii=False))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--matched",action="store_true")
    parser.add_argument("--jobs",type=int,default=2)
    a=parser.parse_args()
    build(read(CONFIG),a.matched,a.jobs)

