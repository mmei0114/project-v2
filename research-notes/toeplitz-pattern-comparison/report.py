"""Aggregate the same-seed Toeplitz results and produce standalone reports."""
from hashlib import sha256
from statistics import mean, median
from pathlib import Path

import numpy as np

from adaptive_mcem import fitted
from run import CONFIG, METHODS, OLD, PHASES, ROOT, dense, digest, location, metadata, module, read, score_with_recall, settings
from study import atomic_json

old_report = module("original_pattern_report", OLD/"report.py")
stat,fmt,interval,tbl,mat = (getattr(old_report,n) for n in ("stat","fmt","interval","tbl","mat"))
certificate = old_report.helper.certificate
METRICS = old_report.METRICS
REC = old_report.REC | {"lag_correlation":"副对角线相关 (h>0)", "eigenvalue_rmse":"前四特征值 RMSE"}
LABEL = dict(original="Original Toeplitz (0.8)",enhanced="Enhanced Toeplitz (0.9)",period3="Period-3 Toeplitz (0.9)",
             mle="Independent PCA-MLE",full="Full Oracle",pca="Rank-4 PCA Oracle",marginal="Marginal-only Oracle",
             latent="True Random Effects Oracle")
LABELS = LABEL
SCENARIOS = ("original","enhanced","period3")
REC_COMPARISON = ("full_relative","pca_relative","nonzero_contrast_error","offdiag_sign_accuracy",
                  "lag_sign_accuracy","lag_rmse","lag_correlation","projection")


def pattern(D, truth):
    p = old_report.pattern(D,truth)
    p["lag_correlation"] = [float(np.corrcoef(m[1:],t[1:])[0,1])
                            for m,t in zip(p["lag"],old_report.subdiags(truth))]
    return p


def class_group_recovery(rows):
    return {
        "AB"[i]:{k:stat([mean(r["pattern"][k][j] for j in (i,i+2)) for r in rows])
                 for k in ("lag_rmse","lag_correlation","lag_sign_accuracy","offdiag_sign_accuracy")}
        for i in range(2)
    }


def collect(plan,scenario):
    path = Path(plan["original"]) if scenario == "original" else location(plan,scenario)
    design = read(ROOT/"original-design-recomputed.json" if scenario=="original" else path/"design.json")
    if design["protocol_sha256"] != digest(CONFIG):
        raise ValueError("Wrong design digest.")
    two_D = np.asarray(design["D"])
    truth = two_D[[0,1,0,1]]
    target = np.asarray(design["target_D"])[[0,1,0,1]]
    rows = []
    for rep in plan["replicates"]:
        folder = path/f"rep-{rep:02d}"
        fit = read(folder/"fit.json")
        oracle = read(folder/"oracle.json")
        if scenario == "original":
            reference = ROOT/f"original-rep-{rep:02d}"/"original-diagnostics.json"
            extra = dense.checked(reference,metadata(plan,scenario,rep))
            if extra["data_hashes"] != oracle["data_hashes"]:
                raise ValueError("Original data digests differ.")
        else:
            if fit["meta"] != oracle["meta"] or fit["meta"] != metadata(plan,scenario,rep):
                raise ValueError("Paired data metadata differ.")
            extra = oracle
        with np.load(folder/"mle-posterior.npz") as archive:
            for key,expected in oracle["data_hashes"].items():
                if sha256(np.ascontiguousarray(archive[key]).tobytes()).hexdigest() != expected:
                    raise ValueError(f"MLE and Oracle used different {key} in {scenario}, repetition {rep}.")
        assessment = {p:{m:score_with_recall(z) for m,z in
                         (fit["assessment"][p]|oracle["assessment"][p]|extra["assessment"][p]).items()}
                      for p in PHASES}
        D = fitted(fit["aligned"]).D
        p = pattern(D,truth)
        recovery = fit["parameters"]|{k:mean(v) for k,v in p.items() if k!="lag"}
        rows.append(dict(rep=rep,assessment=assessment,latent=extra["gaussian"],parameters=recovery,pattern=p,
                         D=D,oracle=oracle,fit=fit,cert=certificate(fit)))
    return dict(design=design,truth=truth,target=target,rows=rows,path=path)


def aggregate(s):
    rows = s["rows"]
    result = {p:{m:{k:stat([r["assessment"][p][m][k] for r in rows]) for k in METRICS}
                   | {"recall":[stat([r["assessment"][p][m]["recall"][j] for r in rows]) for j in range(4)]}
                 for m in METHODS} for p in PHASES}
    gauss = {p:{k:stat([r["latent"][p][k] for r in rows]) for k in ("covariance","covariance_ari","brier","entropy")}
             for p in PHASES}
    gaps = {p:{f"{a}−{b}":{k:stats_difference([r["assessment"][p][a][k] for r in rows],
                                             [r["assessment"][p][b][k] for r in rows])
                          for k in METRICS}
               for a,b in (("full","pca"),("pca","mle"),("full","marginal"))} for p in PHASES}
    certificates = [r["cert"] for r in rows]
    misses = [[r["rep"],p,m,[j+1 for j,v in enumerate(r["assessment"][p][m]["recall"]) if v==0]]
              for r in rows for p in PHASES for m in METHODS if 0 in r["assessment"][p][m]["recall"]]
    return dict(metrics=result,latent=gauss,gaps=gaps,recovery={k:stat([r["parameters"].get(k) for r in rows]) for k in REC},
                pattern_by_covariance_group=class_group_recovery(rows),
                certification=certificates,certified=sum(a["certified"] for a in certificates),zero_recall=misses,
                median_seconds=median(a["wall_seconds"] for a in certificates))


def stats_difference(a,b):
    values = [x-y for x,y in zip(a,b)]
    return dict(stat(values),by_rep=values)


def scenario_pairs(studies):
    pairs = {}
    for a,b in (("enhanced","original"),("period3","enhanced")):
        first,second = studies[a]["rows"],studies[b]["rows"]
        pairs[f"{a}−{b}"] = dict(
            metrics={p:{m:{k:stats_difference([r["assessment"][p][m][k] for r in first],
                                             [r["assessment"][p][m][k] for r in second])
                           for k in METRICS} for m in METHODS} for p in PHASES},
            latent={p:stats_difference([r["latent"][p]["covariance"] for r in first],
                                       [r["latent"][p]["covariance"] for r in second]) for p in PHASES},
            recovery={k:stats_difference([r["parameters"][k] for r in first],[r["parameters"][k] for r in second])
                      for k in REC_COMPARISON})
    return pairs


def vector(a, n=4):
    return ", ".join(fmt(v,n) for v in a)


def ms(s):
    return f'{fmt(s["mean"])} ± {fmt(s["sd"])}'


def gap_row(s):
    return [vector(s["by_rep"]),fmt(s["mean"]),fmt(s["sd"]),interval(s)]


def write_study(key,s,a):
    p = s["path"]
    rows = s["rows"]
    D = np.stack([r["D"] for r in rows])
    Z = np.asarray(s["design"]["Z"])
    center = D.mean(0)
    atomic_json(p/"pattern-results.json",dict(
        truth=pattern(s["truth"],s["truth"]),target=pattern(s["target"],s["truth"]),
        aligned_matrix_mean=pattern(center,s["truth"]),D_mean=center.tolist(),D_sd=D.std(0,ddof=1).tolist(),
        ZDZ_mean=(Z@center@Z.T).tolist(),
        by_rep={str(r["rep"]):dict(r["pattern"],D=r["D"].tolist(),ZDZ=(Z@r["D"]@Z.T).tolist()) for r in rows}))
    atomic_json(p/"summary.json",a)
    atomic_json(p/"replicate-results.json",[
        {k:r[k] for k in ("rep","assessment","latent","pattern","parameters","cert")} for r in rows])
    d = s["design"]
    lines = [f"# {LABEL[key]}","","固定六组设计中的三组。完整精度矩阵、种子、访视方差与边际概率归档在 [design.json](design.json)。",
             "同组 MLE 和 Oracle 的训练及留出响应哈希完全一致。"]
    tbl(lines,"协方差核验",["组","对称误差","正定","秩","迹","最小特征值","条件数","第四与第五特征值差","完整谱（降序）"],
        ([c,fmt(d["symmetry_max_error"]),d["positive_definite"],d["rank"][i],fmt(d["trace"][i],9),
          fmt(d["min_eigenvalues"][i],8),fmt(d["condition_numbers"][i]),fmt(d["rank4_gap"][i],8),
          vector(d["eigenvalues"][i],7)] for i,c in enumerate("AB")))
    tbl(lines,"累计方差解释率",["秩","A","B"],([i+1,fmt(x,7),fmt(y,7)]
        for i,(x,y) in enumerate(zip(*d["cumulative_fraction"]))))
    lines += ["",f'真矩阵 Frobenius 距离为 {d["frobenius_distance"]:.5f}。前四维主角为 {vector(d["leading_angles_deg"],2)} 度。',
              f'真实访视协方差差异范数为 {d["latent_longitudinal_difference_norm"]:.4f}，最大单访视方差差为 {d["visit_variance_ab_max"]:.4f}。',
              f'两个固定效应组的单访视最大概率差分别为 {vector(d["marginal_ab_max_by_fixed"],5)}。独立单维积分最大差为 {d["marginal_adaptive_difference"]:.2g}。']
    tbl(lines,"分类逐组结果",["组","集合","方法",*METRICS.values(),"四类召回率"],
        ([r["rep"],p,LABEL[m],*(fmt(r["assessment"][p][m][k]) for k in METRICS),vector(r["assessment"][p][m]["recall"])]
         for r in rows for p in PHASES for m in METHODS))
    tbl(lines,"均值与样本标准差",["集合","方法",*METRICS.values(),"四类召回率"],
        ([p,LABEL[m],*(ms(a["metrics"][p][m][k]) for k in METRICS),", ".join(ms(z) for z in a["metrics"][p][m]["recall"])]
         for p in PHASES for m in METHODS))
    tbl(lines,"四类混淆矩阵",["组","集合","方法","行: 真实类 / 列: 预测类"],
        ([r["rep"],p,LABEL[m],mat(r["assessment"][p][m]["confusion"])] for r in rows for p in PHASES for m in METHODS))
    lines += ["","边际独立参照的 log score 来自乘积边际。直接观察随机效应的分类只定义协方差二分类。"]
    tbl(lines,"真实随机效应 Oracle",["组","集合","协方差准确率","协方差 ARI","二类 Brier","熵","二类召回","混淆矩阵"],
        ([r["rep"],p,*(fmt(r["latent"][p][k]) for k in ("covariance","covariance_ari","brier","entropy")),
          vector(r["latent"][p]["recall"]),mat(r["latent"][p]["confusion"])] for r in rows for p in PHASES))
    tbl(lines,"真实随机效应 Oracle 汇总",["集合","协方差准确率","协方差 ARI","二类 Brier","熵"],
        ([p,*(ms(a["latent"][p][k]) for k in ("covariance","covariance_ari","brier","entropy"))] for p in PHASES))
    tbl(lines,"同组方法配对差",["集合","比较","指标","逐组差","均值","SD","描述性 95% 区间"],
        ([p,pair,METRICS[k],*gap_row(g)] for p in PHASES for pair,v in a["gaps"][p].items() for k,g in v.items()))
    tbl(lines,"协方差与参数恢复",["指标","组 1","组 2","组 3","均值","SD"],
        ([label,*(fmt(r["parameters"].get(k)) for r in rows),fmt(a["recovery"][k]["mean"]),fmt(a["recovery"][k]["sd"])]
         for k,label in REC.items()))
    tbl(lines,"逐类副对角线曲线与非对角符号恢复",["来源","类","h=0至9","曲线 RMSE","曲线相关(h>0)","曲线符号(h>0)","非对角符号"],
        ([label,j+1,vector(m["lag"][j]),*(fmt(m[k][j]) for k in ("lag_rmse","lag_correlation","lag_sign_accuracy","offdiag_sign_accuracy"))]
         for label,m in [("真值",pattern(s["truth"],s["truth"])),("PCA 目标",pattern(s["target"],s["truth"])),
                        *((f'拟合 {r["rep"]}',r["pattern"]) for r in rows),("对齐后矩阵均值",pattern(center,s["truth"]))]
         for j in range(4)))
    tbl(lines,"类间协方差对比",["组","分类对","真实范数","估计范数","绝对误差","相对误差"],
        ([r["rep"],"/".join(map(str,c["classes"])),*(fmt(c[k]) for k in ("truth_norm","estimated_norm","absolute_error","relative_error"))]
         for r in rows for c in r["parameters"]["covariance_contrasts"]))
    tbl(lines,"原有终点认证",["组","通过","最终训练似然","可识别得分","水平得分","信息最小特征值 / 下界",
         "GH / RQMC 总似然差","确定性 PX 协方差位移 / M-step 得分 / 增益上界","保守参照差",
         "固定 Q R-hat / ESS / MCSE","最差个体 R-hat / ESS","失败项"],
        ([r["rep"],t["certified"],fmt(r["fit"]["likelihood"]["hermite"][-1]["ll"]),fmt(t["score"],8),fmt(t["horizontal"],8),
          vector([t["info_eig"],t["info_lower"]],7),vector(t["independent"],6),
          vector([t["px_movement"]["covariance"],t["px_mstep_score"],t["px_gain_bound"]],8),fmt(t["reference_gap"]),
          vector([t["q_diag"][k] for k in ("rhat","ess","mcse")],6),vector([t["subject_rhat"],t["subject_ess"]],4),
          ", ".join(t["failed"]) or "—"] for r in rows for t in (r["cert"],)))
    tbl(lines,"运行时间与停止",["组","MLE 秒","PX 秒","Newton 秒","认证秒","峰值 GiB","Oracle 秒","PX 原因","Newton 原因"],
        ([r["rep"],*(fmt(t[k],1) for k in ("wall_seconds","px_seconds","newton_seconds")),
          fmt(t["phases"].get("fixed_endpoint_audit"),1),fmt(t["peak_gib"],3),
          fmt(r["oracle"]["wall_seconds"],1),t["px_stop"],t["newton_stop"]] for r in rows for t in (r["cert"],)))
    tbl(lines,"独立积分精度",["组","集合","Oracle","通过","阶或次幂","最大平均后验差","最大 MAP 分歧","最大每人似然差","追加复核"],
        ([r["rep"],p,m,v["passed"],v.get("chosen_power",v.get("chosen_hermite")),
          *(fmt(max(t[k] for t in v["history"][-1]["checks"].values()),7) for k in
          ("mean_abs_probability_difference","map_disagreement","absolute_ll_difference_per_subject")),
          "是" if "initial" in v or any("seed" not in h["hermite"][0] for h in v["history"] if "hermite" in h) else "否"]
         for r in rows for p in PHASES for m,v in r["oracle"]["precision"][p].items()))
    lines += ["","数值认证评估当前局部端点。每组只使用既定单次初始化。逐组拟合参数、完整认证、链诊断及积分历史均保存在相应 rep 目录。",
              "关联图的平均行由标签对齐后的平均协方差计算。"]
    for name,label in (("covariance","协方差"),("correlation","相关系数"),("difference","类间协方差差异"),
                       ("spectrum","特征值谱"),("subdiagonal","副对角线"),("longitudinal","纵向协方差"),
                       ("marginals","边际概率"),("confusion","混淆矩阵")):
        if (p/f"figures/{name}.png").exists():
            lines += ["",f"![{label}](figures/{name}.png)"]
    (p/"report.md").write_text("\n".join(lines)+"\n")


def write_comparison(studies, aggregates, pairs):
    lines = ["# Enhanced Toeplitz 与 Period-3 配对 pilot","",
             "三个 Toeplitz 场景共享完全相同的三组基础随机数、训练和独立留出种子。两套新设计各运行一次预设初始化的三组正式 MLE。",
             "完整逐组结果见 [Enhanced](../enhanced-toeplitz-pilot/report.md) 和 [Period-3](../period3-toeplitz-pilot/report.md)。"]
    reference = [("Original Easy","easy-mle-pilot","means"),("Dense","dense-covariance-pilot","results")]
    refs = {label:{m:read(ROOT.parent/path/"summary.json")[key]["test"][m]["ari"]["mean"] for m in ("mle","pca","full")}
            for label,path,key in reference}
    tbl(lines,"留出四类 ARI",["场景","MLE","PCA Oracle","Full Oracle"],
        [[label,*(fmt(z[m]) for m in ("mle","pca","full"))] for label,z in refs.items()]+
        [[LABEL[s],*(fmt(a["metrics"]["test"][m]["ari"]["mean"]) for m in ("mle","pca","full"))] for s,a in aggregates.items()])
    tbl(lines,"留出 ARI 与协方差分组准确率",["场景","方法","ARI 均值 ± SD","协方差分组均值 ± SD","固定效应分组均值 ± SD"],
        ([LABEL[s],LABEL[m],*(ms(a["metrics"]["test"][m][v]) for v in ("ari","covariance","fixed"))]
         for s,a in aggregates.items() for m in METHODS))
    tbl(lines,"协方差恢复比较",["场景","MLE 留出协方差分组准确率",*(REC[k] for k in REC_COMPARISON),"认证率","MLE 中位秒"],
        ([LABEL[s],fmt(a["metrics"]["test"]["mle"]["covariance"]["mean"]),
          *(fmt(a["recovery"][k]["mean"]) for k in REC_COMPARISON),f'{a["certified"]}/3',fmt(a["median_seconds"],1)]
         for s,a in aggregates.items()))
    group_keys = ("lag_rmse","lag_correlation","lag_sign_accuracy","offdiag_sign_accuracy")
    tbl(lines,"分协方差组的模式恢复",["场景","组",*(REC[k] for k in group_keys)],
        ([LABEL[s],g,*(ms(v[k]) for k in group_keys)] for s,a in aggregates.items()
         for g,v in a["pattern_by_covariance_group"].items()))
    tbl(lines,"三个场景重新计算的设计指标",["场景","组","秩","λmin","条件数","迹","完整特征值","前四解释率",
         "真矩阵 Frobenius 距离","主角（度）","最大边际差（按固定效应组）"],
        ([LABEL[s],group,d["rank"][j],fmt(d["min_eigenvalues"][j],8),fmt(d["condition_numbers"][j]),fmt(d["trace"][j],9),
          vector(d["eigenvalues"][j],7),fmt(d["cumulative_fraction"][j][3],7),fmt(d["frobenius_distance"]),
          vector(d["leading_angles_deg"],2),vector(d["marginal_ab_max_by_fixed"],5)]
         for s,x in studies.items() for d in (x["design"],) for j,group in enumerate("AB")))
    tbl(lines,"严格同种子配对差",["场景差","指标","方法","逐组差","均值","SD","描述性 95% 区间"],
        ([label,METRICS[k],LABEL[m],*gap_row(z)] for label,u in pairs.items() for m,v in u["metrics"]["test"].items()
         for k,z in v.items()))
    tbl(lines,"同种子恢复指标配对差",["场景差","指标","逐组差","均值","SD","描述性 95% 区间"],
        ([label,REC[k],*gap_row(z)] for label,u in pairs.items() for k,z in u["recovery"].items()))
    tbl(lines,"Oracle 与 MLE 的留出差距",["场景","比较","指标","逐组差","均值","SD","描述性 95% 区间"],
        ([LABEL[s],pair,METRICS[k],*gap_row(v[k])] for s,a in aggregates.items() for pair,v in a["gaps"]["test"].items()
         for k in ("ari","covariance","log_per_subject","brier")))
    tbl(lines,"直接观察随机效应的协方差分组准确率",["场景","训练均值 ± SD","留出均值 ± SD"],
        ([LABEL[s],*(ms(a["latent"][p]["covariance"]) for p in PHASES)] for s,a in aggregates.items()))
    tbl(lines,"完全未识别的真实类别",["场景","组","集合","方法","召回率为零的类"],
        ([LABEL[s],r,p,LABEL[m],", ".join(map(str,classes))] for s,a in aggregates.items() for r,p,m,classes in a["zero_recall"]))
    lines += ["","三组配对区间以数据重复为单位，只作描述。跨场景共享潜类和基础随机数，同一共享协方差类在两个新场景的观测完全相同。",
              "Marginal-only 的 log score 来自乘积边际。Full 与 Marginal-only 的差无法给出纵向依赖的独立因果贡献。"]
    if (ROOT/"conclusions.md").exists():
        lines += ["",(ROOT/"conclusions.md").read_text().strip()]
    if (ROOT/"figures/comparison.png").exists():
        lines += ["","![三个 Toeplitz 场景的协方差条纹与留出 ARI](figures/comparison.png)"]
    (ROOT/"report.md").write_text("\n".join(lines)+"\n")
    atomic_json(ROOT/"summary.json",dict(studies=aggregates,pairs=pairs,historical=refs))


def main():
    plan,*_=settings()
    studies={s:collect(plan,s) for s in SCENARIOS}
    aggregates={s:aggregate(x) for s,x in studies.items()}
    for s in plan["scenarios"]:
        write_study(s,studies[s],aggregates[s])
    write_comparison(studies,aggregates,scenario_pairs(studies))
    print({s:a["certified"] for s,a in aggregates.items()},flush=True)


if __name__=="__main__":
    main()
