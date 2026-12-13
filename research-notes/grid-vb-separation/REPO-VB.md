# 保留原仓库 VB 的四类参数共享实验

在原始 Period-3 模拟中，每人仍有 50 次二元观测。沿用上次交叉起点后，原版 VB 的测试集 ARI 从 **0.7348 提高到 0.7901**。这里用同一次拟合的参数均值做预测，只改变拟合后的共享规则。30 组配对中 27 组改善，3 组下降。均值增益为 0.0553，95% 配对区间为 0.0349–0.0757。

## 哪些改动有效

| 初始值 | 直接预测 | 同行同列完全共享 | 完全共享再平均同一对角线 | 网格选择 |
|---|---:|---:|---:|---:|
| 仓库默认 | 0.4647 | 0.4530 | 0.5152 | 0.5138 |
| 上次的交叉起点 | 0.7348 | 0.7795 | 0.7900 | 0.7901 |

- **严格保留默认起点**时，网格选择的平均增益为 0.0490，95% 配对区间为 0.0213–0.0768。24 组改善，6 组下降。直接强制共享会降低平均成绩。默认起点没有预先给出四类的行列顺序，需要从拟合后的参数中推断，容易配错。
- **沿用交叉起点**时，直接预测和网格选择之间的差异只来自参数共享。完全共享再按对角线平均已取得 0.7900。网格搜索带来的额外差异仅约 0.0001。若要在课堂上说明一个简单版本，先展示同行、同列及对角线平均就足够了。
- 同一批测试数据的已知参数参照为 0.8159。交叉起点的网格方案比该参照平均低 0.0258。原设定下网格方案有 13/30 组超过 0.8，最高 0.8717。未达到平均 ARI 0.9。本实验没有使用此前为高可分性模拟设计的均值或协方差。
- 每次拟合包含初值、650 步原始更新、后验抽样和内置诊断。默认和交叉两种起点分别平均耗时 14.84 和 15.32 秒，未计共享与预测。72 次拟合的 ELBO 记录均有限，最后一次高于或等于第一次。随机优化的这项检查不能证明已达到全局最优。

## 用仓库的后验预测口径复核

上表采用全局参数的变分中心和 512 点重要性积分，便于在同一组拟合上比较四种共享方式。另按 [bayes.py](../period3-final-extension/bayes.py) 的二元预测流程，从原版 VB 的 2,048 次全局抽样中固定抽取 32 次，逐次执行同一共享规则。每次用 256 个积分点，先平均联合概率，再归一化。两种方式的比较共用抽样编号和积分随机数。

| 初始值 | 原版后验预测 ARI | 共享后预测 ARI | 配对增益 | 增益的 95% 区间 |
|---|---:|---:|---:|---:|
| 仓库默认 | 0.4655 | 0.5158 | +0.0503 | 0.0239–0.0767 |
| 交叉起点 | 0.7334 | 0.7902 | +0.0568 | 0.0360–0.0777 |

先复核编号 301–310，随后按完全相同的规则扩展至其余 20 组。表中列出全部 30 组结果。[repo_pp.py](repo_pp.py) 仅实现二元预测所需的计算，避免加载归档程序中的 Linux 资源监控依赖。编号 301 的前 15 名测试者还与单独载入的归档预测函数做过核对，最大概率差小于 2×10⁻¹⁰，分类相同。共享后的抽样是原后验抽样的确定性变换，不代表重新拟合了一个带共享先验的模型。

## 方法

1. [repo_fit.py](repo_fit.py) 直接调用 [src/vb.py](../../src/vb.py) 中的 `variational_fit`，保留四类、秩四、载荷先验标准差 0.65、650 步及原 Adam 更新。仓库的 `src/model.py` 和 `src/vb.py` 与上游提交 `e91934a` 一致。交叉起点调用前一版 [features.py](features.py)，默认起点调用 `model.initialize(..., mode=0)`。数据、训练响应、测试响应和初值代码都没有修改。
2. 对交叉起点按既定的 2×2 顺序配对。默认起点则从四个类别的三种两两配对中，选固定效应差平方和最小的一种作为同行，再在另两种中选协方差差平方和最小的一种作为同列。配对只访问拟合参数。后验抽样也使用同一个配对。
3. [repo_pool.py](repo_pool.py) 使每类固定效应按强度 $a$ 靠近同行均值，使每类随机效应协方差 $D=AA^T$ 按强度 $b$ 靠近同列均值。共享协方差避免了载荷列的正负号与旋转歧义。混合权重保持原值。
4. 原模型中协方差只取决于两个系数下标的间隔。利用这一假设，可在同列目标矩阵中把同一条对角线上的元素替换为其均值。这一步只对随机效应的系数协方差求平均，不涉及受试者观测值。最后调用仓库的 `model.loadings` 保留最多四个正特征方向。截断后矩阵未必仍严格满足对角线恒定的条件。对于没有该相关结构的数据，需重新验证这一假设。
5. 两种起点分别用 807–812 六组做校准，每组 400 人拟合、另外 120 人计算边际对数似然，调参不读取真实类别。两种对角线处理方式分别复用上次的 `coarse_to_fine` 网格函数，依次用 0.5、0.25、0.125 搜索平均验证对数似然最大的强度。所有候选共用 64 个随机化积分点。两套规则均选中对角线平均，同列强度为 1，同行强度分别为 0.125 和 0.75。只复用了网格循环，没有调用上次另写的 VB 更新。
6. 冻结规则后在 301–330 三十个新编号上评估。每组独立生成 400 名训练受试者和 120 名测试受试者。两种起点共享数据和随机种子。所有重复都计入结果，测试标签仅用于评价。区间采用重复之间的配对差及 t 分布计算。对照前一版的不同编号结果时，不能把跨批次差值归因于方法。

## 快速使用

在 `research-notes/grid-vb-separation` 目录运行。环境为 Python 3.13.3、PyTorch 2.11.0 CPU。先安装依赖，再核对随附的逐组记录。

```sh
python -m pip install -r requirements-core.txt
python -m unittest -v
python repo_summary.py repo-results
```

直接使用已校准的参数共享规则时，可以按以下方式同时取得两套点预测。若需要完全保留仓库默认初始化，将 `start` 设为 `"default"`。

```python
from repo_fit import fit_and_pool
from panels import parameters, sample, SEEDS
from model import integrate

train, test, _, seed = sample(301, parameters())
s = SEEDS[300]
raw, pooled, info = fit_and_pool(train, seed, s["fit_seed"], start="crossed")
for p in (raw, pooled):
    tau = integrate(test, p, 9, s["test_integration_seed"])["tau"]
    print(tau.argmax(axis=1))
```

从头重跑全部比较时使用新的输出目录，拟合过程会保存中间文件，后续步骤无需重复训练。

```sh
python repo_fit.py new-core --start default
python repo_fit.py new-core --start crossed
python repo_check.py new-core --start default --calibrate
python repo_check.py new-core --start crossed --calibrate
python repo_check.py new-core --start default
python repo_check.py new-core --start crossed
python repo_pp.py new-core
python repo_summary.py new-core --write-reference
```

[默认起点选参](repo-results/default-rule.json) · [交叉起点选参](repo-results/crossed-rule.json) · [默认起点记录](repo-results/default-scores.csv) · [交叉起点记录](repo-results/crossed-scores.csv) · [后验预测](repo-results/posterior.csv) · [真参数参照](repo-results/original-reference.csv)
