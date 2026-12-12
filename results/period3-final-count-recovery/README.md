# Period-3 计数响应恢复

原预检和非计数结果来自同级 period3-final-extension。此目录保存本轮专项记录。正式数值阈值来自原 guarded-validation 与 endpoint-certificate 配置。原预检 ID 36，独立预检 ID 74，余下 ID 来自原 S10。新旧数据、优化终点和运行状态分别保存。

## 监控

在服务器运行：

```sh
cat /root/period3-extension-project/results/period3-final-count-recovery/monitor/progress.log
watch -n 5 cat /root/period3-extension-project/results/period3-final-count-recovery/monitor/progress.log
tail -f /root/period3-extension-project/results/period3-final-count-recovery/monitor/events.log
```

本地镜像：

```sh
cat '/Users/dum/Documents/本科资料/贝叶斯/project-v2/results/period3-final-count-recovery/monitor/progress.log'
```

研究报告位于 reports/。review-package/ 的综合 Markdown 内嵌原主实验、敏感性、基准、VB、错设 K、多起点和秩 Oracle 的统计结果。逐任务数据与核验分开存档。

## 复现与独立校验

原考察路径、M-step 局部配对比较及稳定 Poisson Q 的验证分别使用 diagnose.py、local_test.py 和 safety_check.py。全部入口位于 research-notes/period3-final-count-recovery。完整运行需要服务器 myconda、PYTHONPATH=src、现有冻结归档及单线程数值库环境。若单独重查某项，先在新结果目录运行并保存不同版本。

本地结果重算使用：

```sh
PYTHONPATH=src conda run -n yellow python research-notes/period3-final-count-recovery/recovery_report.py
PYTHONPATH=src conda run -n yellow python research-notes/period3-final-count-recovery/review.py
```

服务器任务与局部数值核验都结束后，会生成文件清单。在本目录运行 `shasum -a 256 -c manifest/remote-results.sha256` 检查逐项回传。
