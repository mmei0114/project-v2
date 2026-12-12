"""Summarize paired Toeplitz fits, original certifications, and signed recovery."""
import hashlib
from importlib.util import module_from_spec,spec_from_file_location
from statistics import mean,median

import numpy as np

from adaptive_mcem import fitted
from run import DIR,METHODS,ROOT,inputs,read,settings
from study import atomic_json

spec=spec_from_file_location("toeplitz_easy_report",DIR.parent/"easy-mle-pilot"/"report.py")
helper=module_from_spec(spec)
spec.loader.exec_module(helper)
stat,fmt,interval,tbl,mat=helper.stat,helper.fmt,helper.interval,helper.tbl,helper.mat
METRICS=helper.METRICS|{"covariance_ari":"协方差组 ARI"}
LABELS=dict(mle="Independent PCA-MLE",full="Full Oracle",pca="Rank-4 PCA Oracle")
REC=dict(full_relative="相对满秩误差",pca_relative="相对 PCA 目标误差",nonzero_contrast_error="异组差异相对误差",
         null_contrast_norm="同组差异绝对范数",offdiag_relative="非对角相对误差",signed_correlation="有符号非对角相关",
         offdiag_sign_accuracy="逐元素非对角符号准确率",diag_relative="对角方差相对误差",diag_rmse="对角方差 RMSE",
         projection="主投影误差",beta_rmse="β RMSE",pi_rmse="π RMSE",
         longitudinal_relative="纵向协方差相对误差",longitudinal_offdiag_relative="纵向非对角相对误差",
         lag_rmse="副对角线曲线 RMSE",lag_rmse_off="副对角线曲线 RMSE (h>0)",lag_sign_accuracy="副对角线符号准确率 (h>0)",
         lag_decay_fraction="绝对值相邻递减比例 (h>0)")


def subdiags(a):
    return np.stack([a.diagonal(offset=h,axis1=-2,axis2=-1).mean(-1) for h in range(a.shape[-1])],axis=-1)


def pattern(a,truth):
    indices=np.triu_indices(truth.shape[-1],1)
    v,w=a[:,indices[0],indices[1]],truth[:,indices[0],indices[1]]
    diag=a.diagonal(axis1=1,axis2=2)-truth.diagonal(axis1=1,axis2=2)
    base_diag=truth.diagonal(axis1=1,axis2=2)
    lag,true_lag=subdiags(a),subdiags(truth)
    return dict(lag=lag.tolist(),lag_rmse=np.sqrt(np.mean((lag-true_lag)**2,axis=1)).tolist(),
                lag_rmse_off=np.sqrt(np.mean((lag[:,1:]-true_lag[:,1:])**2,axis=1)).tolist(),
                lag_sign_accuracy=(np.sign(lag[:,1:])==np.sign(true_lag[:,1:])).mean(1).tolist(),
                lag_decay_fraction=(np.diff(abs(lag[:,1:]),axis=1)<0).mean(1).tolist(),
                offdiag_sign_accuracy=(np.sign(v)==np.sign(w)).mean(1).tolist(),
                signed_correlation=[float(np.corrcoef(x,y)[0,1]) for x,y in zip(v,w)],
                diag_rmse=np.sqrt(np.square(diag).mean(1)).tolist(),
                diag_relative=(np.linalg.norm(diag,axis=1)/np.linalg.norm(base_diag,axis=1)).tolist())


def collect():
    plan,pilot,cal,_=settings()
    truth,target,design=inputs(plan,pilot,cal)
    rows=[]
    for i in plan["replicates"]:
        folder=ROOT/f"rep-{i:02d}"
        fit,oracle=map(read,(folder/"fit.json",folder/"oracle.json"))
        if fit["meta"]!=oracle["meta"]:
            raise ValueError(f"Mismatched metadata in replicate {i}.")
        with np.load(folder/"mle-posterior.npz") as a,np.load(folder/"oracle.npz") as b:
            if any(hashlib.sha256(np.ascontiguousarray(a[k]).tobytes()).hexdigest()!=v for k,v in oracle["data_hashes"].items()):
                raise ValueError(f"MLE and Oracle data differ in replicate {i}.")
            for phase in ("train","test"):
                assert all(len(b[f"{phase}_{method}"])==len(a[f"{phase}_y"]) for method in ("full","pca"))
        fit["assessment"]={p:fit["assessment"][p]|oracle["assessment"][p] for p in ("train","test")}
        fit["oracle"]=oracle
        fit["pattern"]=pattern(fitted(fit["aligned"]).D,truth.D)
        fit["parameters"].update({k:mean(v) for k,v in fit["pattern"].items() if k!="lag"})
        rows.append(fit)
    return plan,truth,target,design,rows


def historical(rows):
    folders={"Original Easy":"easy-mle-pilot","Dense":"dense-covariance-pilot"}
    existing=next((p for p in (ROOT.parent/"structured-dense-covariance-pilot",ROOT.parent/"structured-dense-pilot")
                   if (p/"summary.json").is_file()),None)
    if existing:
        folders["Structured Dense"]=existing.name
    out={}
    for k,folder in folders.items():
        f=ROOT.parent/folder
        s=read(f/"summary.json")
        data=(s["means"] if "means" in s else s["results"])["test"]
        all_={m:data[m]["ari"]["mean"] for m in METHODS}
        out[k]=dict(ari=all_,n=data["mle"]["ari"]["n"],pairs=None)
        if k=="Structured Dense":
            continue
        matched={}
        recovery={}
        for r in rows:
            home=f/f"rep-{r['rep']:02d}"
            if k=="Dense":
                a,b=read(home/"fit.json"),read(home/"oracle.json")
                historical_seed=a["meta"]
                old=a["assessment"]["test"]|b["assessment"]["test"]
            else:
                a=read(home/"result.json")
                historical_seed=a
                old=a["assessment"]["test"]
            for seed in ("data_seed","test_seed"):
                assert historical_seed[seed]==r["meta"][seed]
            matched[r["rep"]]=old
            recovery[r["rep"]]=a["parameters"]
        out[k].update(matched_means={m:mean(matched[i][m]["ari"] for i in matched) for m in METHODS},
                      pairs={m:stat([r["assessment"]["test"][m]["ari"]-matched[r["rep"]][m]["ari"] for r in rows]) for m in METHODS},
                      by_rep={str(r["rep"]):{m:r["assessment"]["test"][m]["ari"]-matched[r["rep"]][m]["ari"] for m in METHODS}
                              for r in rows},
                      recovery={key:dict(
                          matched_mean=mean(recovery[r["rep"]][key] for r in rows),
                          paired=stat([r["parameters"][key]-recovery[r["rep"]][key] for r in rows]))
                          for key in ("full_relative","pca_relative","nonzero_contrast_error","projection")})
    return out


def main():
    _,truth,target,design,rows=collect()
    assays={s:{m:{k:stat([r["assessment"][s][m][k] for r in rows]) for k in METRICS} for m in METHODS} for s in ("train","test")}
    gaps={s:{f"{a}−{b}":{k:stat([r["assessment"][s][a][k]-r["assessment"][s][b][k] for r in rows]) for k in METRICS}
             for a,b in (("full","pca"),("pca","mle"))} for s in assays}
    rec={k:stat([r["parameters"][k] for r in rows]) for k in REC}
    audits=[helper.certificate(r) for r in rows]
    compare=historical(rows)
    matrices=np.array([fitted(r["aligned"]).D for r in rows])
    averaged=matrices.mean(0)
    ps=pattern(target.D,truth.D)
    pp=pattern(averaged,truth.D)
    Z=np.array(design["Z"])
    atomic_json(ROOT/"pattern-results.json",dict(by_rep={
                    str(r["rep"]):dict(r["pattern"],D=d.tolist(),ZDZ=(Z@d@Z.T).tolist())
                    for r,d in zip(rows,matrices)},
                truth_curve=subdiags(truth.D).tolist(),pca=ps,mean_fit=pp,mean_D=averaged.tolist(),
                fitted_D_sd=matrices.std(0,ddof=1).tolist(),mean_ZDZ=(Z@averaged@Z.T).tolist()))
    oracle_failures={p:{m:sum(not r["oracle"]["precision"][p][m]["passed"] for r in rows) for m in ("full","pca")} for p in assays}
    atomic_json(ROOT/"summary.json",dict(results=assays,gaps=gaps,parameters=rec,certification=audits,oracle_failures=oracle_failures,
                                       comparison=compare,median_seconds=median(a["wall_seconds"] for a in audits),
                                       test_confusion={m:np.sum([r["assessment"]["test"][m]["confusion"] for r in rows],axis=0).tolist() for m in METHODS}))
    lines=["# Toeplitz 协方差 pilot","",
           "固定 ρ=0.8。Dense 的前三组训练与独立留出种子原样使用，共享潜类和基础随机数。端点用冻结的无结构 Independent PCA-MLE 及原有认证。",
           "[完整设计数据和矩阵](design.json) · [前置核验](preflight.md) · [推导和指标](../../theory/toeplitz-covariance-pilot.md) · [日志](run.log)"]
    tbl(lines,"设计性质",["组","迹","最小特征值","λ4−λ5","潜变量访视方差范围","完整特征值降序"],
        ([label,fmt(design["trace"][i],9),fmt(design["min_eigenvalues"][i],8),fmt(design["rank4_gap"][i],8),
          " ~ ".join(fmt(x) for x in (min(design["visit_variance"][i]),max(design["visit_variance"][i]))),
          ", ".join(fmt(v,7) for v in design["eigenvalues"][i])] for i,label in enumerate("AB")))
    tbl(lines,"各秩累计方差解释率",["秩","A","B"],([j+1,fmt(a,6),fmt(b,6)]
               for j,(a,b) in enumerate(zip(*design["cumulative_fraction"]))))
    lines+=["",f'相同坐标方差为 {design["coordinate_variances"][0][0]:.9f}。真矩阵 Frobenius 距离为 {design["frobenius_distance"]:.6f}。 '
            f'四个主角为 {", ".join(fmt(x,2) for x in design["leading_angles_deg"])} 度。',
            f'访视方差的最大组间差为 {design["visit_variance_ab_max"]:.4f}，两个固定效应组的最大边际概率差为 '+
            " / ".join(fmt(x,5) for x in design["marginal_ab_max_by_fixed"])+"。",
            f'纵向协方差差值的 Frobenius 范数为 {design["latent_longitudinal_difference_norm"]:.4f}。'
            f'一维边际概率的两阶积分最大差为 {design["marginal_quadrature_max_diff"]:.2e}。',
            "完整精度的系数矩阵和 50×50 时间矩阵见设计 JSON。"]
    tbl(lines,"真系数矩阵的各条副对角线",["偏移 h","协方差 A","协方差 B"],
        ([h,fmt(design["D"][0][0][h],9),fmt(design["D"][1][0][h],9)] for h in range(10)))
    tbl(lines,"训练与留出均值和标准差",["集合","方法",*METRICS.values()],
        ([p,LABELS[m],*(f'{fmt(assays[p][m][k]["mean"])} ± {fmt(assays[p][m][k]["sd"])}' for k in METRICS)]
         for p in assays for m in METHODS))
    tbl(lines,"逐组分类与对数得分",["重复","集合","方法",*METRICS.values()],
        ([r["rep"],p,LABELS[m],*(fmt(r["assessment"][p][m][k]) for k in METRICS)] for r in rows for p in assays for m in METHODS))
    tbl(lines,"四类混淆矩阵",["重复","集合","方法","行是真类，列是预测"],
        ([r["rep"],p,LABELS[m],mat(r["assessment"][p][m]["confusion"])] for r in rows for p in assays for m in METHODS))
    tbl(lines,"逐组 ARI 差",["组","集合","Full 减 PCA","PCA 减 MLE"],
        ([r["rep"],p,*(fmt(r["assessment"][p][a]["ari"]-r["assessment"][p][b]["ari"]) for a,b in (("full","pca"),("pca","mle")))]
         for r in rows for p in assays))
    tbl(lines,"配对差及其不确定性",["集合","比较","指标","平均","SD","描述性 95% 区间"],
        ([p,c,METRICS[k],fmt(z["mean"]),fmt(z["sd"]),interval(z)] for p,a in gaps.items() for c,b in a.items() for k,z in b.items()))
    tbl(lines,"参数和条纹恢复",["指标","组 1","组 2","组 3","均值","SD"],
        ([title,*(fmt(r["parameters"][k]) for r in rows),fmt(rec[k]["mean"]),fmt(rec[k]["sd"])] for k,title in REC.items()))
    tbl(lines,"逐类条纹恢复",["来源","类别","h=0 至 9 的曲线","曲线 RMSE","h>0 符号准确率","非对角元素符号准确率","h>0 衰减比例"],
        ([name,k+1,", ".join(fmt(x) for x in row["lag"][k]),*(fmt(row[q][k]) for q in
          ("lag_rmse","lag_sign_accuracy","offdiag_sign_accuracy","lag_decay_fraction"))]
         for name,row in [("PCA target",ps),*((f'MLE {r["rep"]}',r["pattern"]) for r in rows),("MLE 平均矩阵",pp)] for k in range(4)))
    tbl(lines,"类间差异矩阵逐组误差",["组","类对","真实范数","估计范数","绝对误差","相对误差"],
        ([r["rep"],"/".join(map(str,x["classes"])),*(fmt(x[k]) for k in ("truth_norm","estimated_norm","absolute_error","relative_error"))]
         for r in rows for x in r["parameters"]["covariance_contrasts"]))
    tbl(lines,"冻结终点认证",["组","认证","最终训练似然","可识别得分","信息下界","GH / RQMC 差","PX 协方差位移",
         "PX 残差","保守参照差","固定 Q R-hat / ESS / MCSE","失败项"],
        ([r["rep"],a["certified"],fmt(r["likelihood"]["hermite"][-1]["ll"]),fmt(a["score"],7),fmt(a["info_lower"],7),
          " / ".join(map(fmt,a["independent"])),fmt(a["px_movement"]["covariance"],7),fmt(a["px_mstep_score"],8),fmt(a["reference_gap"]),
          " / ".join(fmt(a["q_diag"][k],6) for k in ("rhat","ess","mcse")),", ".join(a["failed"]) or "—"] for r,a in zip(rows,audits)))
    tbl(lines,"计算和优化停止",["组","PX 秒","Newton 秒","认证秒","MLE 总秒","峰值 GiB","Oracle 秒","PX 停止","Newton 停止"],
        ([r["rep"],fmt(a["px_seconds"],1),fmt(a["newton_seconds"],1),fmt(a["phases"].get("fixed_endpoint_audit"),1),
          fmt(a["wall_seconds"],1),fmt(a["peak_gib"],2),fmt(r["oracle"]["wall_seconds"],1),a["px_stop"],a["newton_stop"]]
         for r,a in zip(rows,audits)))
    tbl(lines,"确定性映射与独立诊断",["组","水平坐标得分","最小信息特征值","信息积分差",
         "PX β / π 最大位移","PX 似然增益上界","PX 高阶映射差","最差个体 R-hat","最小个体 ESS","个体 MCMC 通过"],
        ([a["rep"],fmt(a["horizontal"],8),fmt(a["info_eig"],8),fmt(a["info_diff"],8),
          " / ".join(fmt(a["px_movement"][k],7) for k in ("beta","pi")),
          fmt(a["px_gain_bound"],8),fmt(a["px_max_order_difference"],8),fmt(a["subject_rhat"],7),
          fmt(a["subject_ess"],1),a["subject_passed"]] for a in audits))
    tbl(lines,"Oracle 积分检查",["组","集合","Oracle","通过","最终阶/次幂","最大平均后验差","最大 MAP 分歧","最大每人似然差"],
        ([r["rep"],p,m,a["passed"],a.get("chosen_power",a.get("chosen_hermite")),
          fmt(max(x["mean_abs_probability_difference"] for x in a["history"][-1]["checks"].values()),7),
          fmt(max(x["map_disagreement"] for x in a["history"][-1]["checks"].values())),
          fmt(max(x["absolute_ll_difference_per_subject"] for x in a["history"][-1]["checks"].values()),6)]
         for r in rows for p,b in r["oracle"]["precision"].items() for m,a in b.items()))
    tbl(lines,"对齐权重与协方差组分离",["组","π₁–π₄","组 A 与 B 合并协方差的主角（度）",
         "同组类 1/3 与类 2/4 的投影距离"],
        ([r["rep"],", ".join(map(fmt,r["aligned"]["pi"])),
          ", ".join(fmt(x,2) for x in r["parameters"]["pooled_group_angles"]),
          ", ".join(map(fmt,r["parameters"]["within_group_projection_distances"]))] for r in rows))
    tbl(lines,"跨场景描述性参考",["场景","重复数","MLE 留出 ARI","PCA Oracle 留出 ARI","Full Oracle 留出 ARI"],
        [*([k,s["n"],*(fmt(s["ari"][m]) for m in ("mle","pca","full"))] for k,s in compare.items()),
         *([] if "Structured Dense" in compare else [["Structured Dense","无可用完成记录","—","—","—"]]),
         ["Toeplitz",len(rows),*(fmt(assays["test"][m]["ari"]["mean"]) for m in ("mle","pca","full"))]])
    tbl(lines,"严格同种子比较",["参照","方法","历史前 3 组均值","Toeplitz 减参照平均","区间","逐组差"],
        ([k,m,fmt(s["matched_means"][m]),fmt(g["mean"]),interval(g),", ".join(fmt(v[m]) for v in s["by_rep"].values())]
         for k,s in compare.items() if s["pairs"] for m,g in s["pairs"].items()))
    tbl(lines,"同种子协方差恢复比较",["参照","指标","历史前 3 组均值","Toeplitz 减参照","区间"],
        ([k,REC[m],fmt(g["matched_mean"]),fmt(g["paired"]["mean"]),interval(g["paired"])]
         for k,s in compare.items() if s["pairs"] for m,g in s["recovery"].items()))
    lines+=["","配对区间以三组数据为单位，仅作描述。共享基础随机数不使不同 DGP 产生相同观测，跨 DGP 差异可能同时包含边际信号、纵向依赖和谱结构的变化。",
            "跨重复均值使用训练标签对齐。数值认证是局部终点证据。每组固定同一初始化规则和单次启动，无法测量初始化敏感性。"]
    if (ROOT/"conclusions.md").exists():
        lines+=["",(ROOT/"conclusions.md").read_text().strip()]
    for name,caption in (("covariance","跨重复平均系数协方差"),("correlation","跨重复平均系数相关"),
                         ("difference","真实、截断与平均估计类间差异"),("spectrum","完整特征值谱"),
                         ("subdiagonal","各类副对角线曲线"),("longitudinal","完整 50×50 时间协方差"),
                         ("marginals","原访视网格边际概率"),("confusion","四类混淆矩阵")):
        if (ROOT/f"figures/{name}.png").exists():
            lines+=["",f"![{caption}](figures/{name}.png)"]
    lines+=["","[逐组协方差、相关、类间差异、纵向及边际图目录](figures/) · [条纹数值及跨重复平均矩阵](pattern-results.json)"]
    (ROOT/"report.md").write_text("\n".join(lines)+"\n")
    print(f"{len(rows)} fits, {sum(a['certified'] for a in audits)} certificates, Oracle failures={oracle_failures}.",flush=True)


if __name__=="__main__":
    main()
