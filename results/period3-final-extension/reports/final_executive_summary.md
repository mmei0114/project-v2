# 项目补充实验

| 终态 | 任务数 |
|---|---|
| complete | 313 |
| blocked | 18 |

冻结的主实验有 92/100 组通过局部数值认证。全部 MLE 的平均留出 ARI 为 0.64144，平均满秩协方差相对误差为 0.40524。K-means 的配对留出 ARI 差为 -0.33833。Full Oracle 与 rank-4 PCA Oracle 的平均配对差为 0.010577，PCA Oracle 与 MLE 的配对差为 0.14215。

默认 VB 留出 ARI 的均值为 0.43993，配对差区间为 [-0.25074, -0.16675]。先验比较涉及 10 组预先指定数据，覆盖率受低秩模型错设和变分近似共同影响。

两个计数族各保留一次完整预检。由于数值可靠性不足，后续计数任务依据门槛暂停，共 18 项标记为阻塞。

[main_experiment_analysis](main_experiment_analysis.md) · [convergence_and_failure_analysis](convergence_and_failure_analysis.md) · [baseline_comparison](baseline_comparison.md) · [bayesian_extension](bayesian_extension.md) · [prior_sensitivity](prior_sensitivity.md) · [multistart_stability](multistart_stability.md) · [sensitivity_analysis](sensitivity_analysis.md) · [rank_oracle_analysis](rank_oracle_analysis.md) · [computational_cost](computational_cost.md) · [course_requirement_checklist](course_requirement_checklist.md)
