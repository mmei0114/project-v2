# 计数模型的目标和数值验证

设给定类别 k 和标准正态得分 u 后的预测量为 η = Xβ_k + ZA_ku。对数率 η 与均值 μ=exp(η) 对应。Poisson 的对数密度为 yη−μ−logΓ(y+1)，得分为 y−μ，负二阶导数为 μ。候选步的指数不可表示时，计数 M-step 线搜索拒绝该步。权重为零的项按积分或掩码定义贡献零。

NB2 的 size φ 固定为 3。令 d=η−logφ，便有 log p(y|η) = logΓ(y+φ)−logΓ(φ)−logΓ(y+1)−y softplus(−d)−φ softplus(d)。得分为 y−(y+φ) sigmoid(d)，负二阶导数为 (y+φ) sigmoid(d) sigmoid(−d)。用 logaddexp 实现 softplus。概率接口的成功概率可能舍入为 1，故最负 η 的数值验证使用稳定公式和有限差分。

给定固定的 MCEM 样本及 Rao–Blackwell 权重 w，令行向量 v=(x, z⊗u)，Q 对类内参数的导数为 Σwvℓ′，负 Hessian 为 Σwℓ″₋ vᵀv。矩阵半正定。M-step 中对角缩放并对求解方向阻尼，线搜索始终以原未惩罚 Q 检查下降。高维张量通过逐受试者对 u 的加权零阶、一阶及二阶矩收缩。原阈值按类权重和访视数归一化。扩展协方差 CM 更新仍为 Ψ=Σwu uᵀ/Σw，回到原模型 A←A chol(Ψ)，于是 A_new A_newᵀ=A Ψ Aᵀ。MCMC 核、分布、DGP、认证阈值原样沿用。

对观测得分，Fisher 恒等式给出 E[s_complete|y]。Louis 信息为 E[I_complete|y]−Cov(s_complete|y)，在原旋转约束坐标评估。局部验证保持积分节点固定，分别对 β、载荷、logit 概率和 β–载荷组合方向做中心有限差分。局部测试同时回放已冻结随机数的第一批抽样，比较不同内层求解的 Q、残差和时间。局部验证只检验这些测试状态，完整认证仍需新终点、独立积分和独立链。

高阶自适应 Gauss–Hermite 与多个独立 scrambled Sobol Student-t 重要性参照分别核对似然、后验概率和 MAP。积分精度阈值使用原协议。比较每个受试者的 log mixture mass 和类别后验误差，并保留同一最差受试者的真实计数规模。
