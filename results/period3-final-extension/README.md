# Period-3 补充研究

服务器项目为 `/root/period3-extension-project`，计算与总结保存在 `/root/period3-extension-project/results/period3-final-extension`。本地镜像位于本目录。冻结的 100 组主实验位于同级 `period3-final-1000/`。新增任务清单内有 140 次 MLE、60 次 VB、100 组 K-means、30 组 Oracle 秩试验，另有 1 个主实验归档分析任务。正式预算包含通过预检的正式个案。

```sh
ssh -p 28419 root@px2-jcy.matpool.com
cat /root/period3-extension-project/results/period3-final-extension/monitor/progress.log
watch -n 5 cat /root/period3-extension-project/results/period3-final-extension/monitor/progress.log
tail -f /root/period3-extension-project/results/period3-final-extension/monitor/events.log
```

运行环境为已有的 `myconda`，每个数值 worker 单线程。队列按资源、前置检查及各任务完成情况动态分派。CPU 和内存受到容器限制。暂停和恢复分别使用 `bash research-notes/period3-final-extension/launch.sh stop` 和 `bash research-notes/period3-final-extension/launch.sh start`，从服务器项目根目录运行。已有任务完成并留下各自检查点。

同一训练与留出数据由归档响应、基础类别、正态数和均匀数核对。计数族使用共同 log offset，按解析边际计数均值 2 校准。点均值校准并不能消除 lognormal 混合造成的稀疏和长尾，逐组分布及数值证据记录在相应预检。K 错设和计数预检门槛仅用于限制无效实现的进一步分派，终点认证阈值保持冻结。VB 默认与敏感先验的载荷标准差为 0.65 和 0.35。高秩 Oracle 保留原精度标准，八阶额外采用预定墙钟预算。

两种计数族均完成一组预检。Poisson 的 rank-4 Oracle 积分未达到独立精度要求。负二项四项 Oracle 均达到精度要求，MLE 终点的独立似然、得分、曲率、固定点及局部参照等检查仍失败。两种计数族各有九个后续任务因前置检查失败而暂停。负二项的九个队列入口留下了提前退出记录，未开始拟合。原始队列状态和更正均保留。

## 结果复现

逐组输入、预测、参数及数值轨迹在 `tasks/`，任务 ID、种子和配对数据集合在 `manifest/tasks.json`。多起点按照训练端点的最高阶 Gauss–Hermite 和最后两次独立 RQMC 的区间决策，积分区间重叠时选编号最小的认证起点。`code_snapshot/` 保存原始运行快照和汇总版本。`beamer-ready/` 保存可单独引用的 LaTeX 表格和 PDF 图，正式 Beamer 不属于此归档。

在服务器项目根目录执行以下命令可重建汇总和图表。定稿的 SHA-256 清单生成后，应在另一目录重建图表，以保留已校验的文件。

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  /root/miniconda3/envs/myconda/bin/python research-notes/period3-final-extension/report.py
```

在本地项目根目录核对 SHA-256 并独立重算统计量。

```sh
conda run -n yellow python research-notes/period3-final-extension/verify.py
```

[任务清单](manifest/tasks.json) · [进度](monitor/progress.log) · [结果汇总](summaries/extension-analysis.json)
