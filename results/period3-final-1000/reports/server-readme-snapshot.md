# 正式 Period-3 Monte Carlo

服务器项目目录为 `/root/period3-final-project`。结果目录为 `/root/period3-final-project/results/period3-final-1000`。本地镜像位于当前项目的 `results/period3-final-1000/`。

连接服务器后可从任意目录运行：

```sh
cat /root/period3-final-project/results/period3-final-1000/monitor/progress.log
watch -n 5 cat /root/period3-final-project/results/period3-final-1000/monitor/progress.log
tail -f /root/period3-final-project/results/period3-final-1000/monitor/events.log
tail -n 50 /root/period3-final-project/results/period3-final-1000/monitor/failures.log
tmux ls
```

连接入口为 `ssh -p 29282 root@px2-jcy.matpool.com`。环境为服务器已有的 `myconda`。tmux 会话名称为 `period3-final-1000`。

安全暂停和恢复：

```sh
cd /root/period3-final-project
bash research-notes/period3-final-1000/launch.sh stop
# 等 progress.log 显示 PAUSED 后恢复。容器重启后也运行下列恢复命令。
bash research-notes/period3-final-1000/launch.sh start
```

调度器停止领取任务并等待已有任务落盘。重新启动时跳过已完成记录，验证代码与种子哈希，可从完整优化、认证和 Oracle 检查点续跑。当前服务器为以 tini 为 PID 1 的容器，容器重启后的重新启动需运行上述命令。

本地同步支持 SSH key 或已有认证连接。建议从本地项目根目录执行：

```sh
ssh -p 29282 -MNf -S /tmp/period3-matpool-29282.sock root@px2-jcy.matpool.com
conda run --no-capture-output -n yellow python research-notes/period3-final-1000/sync.py --socket /tmp/period3-matpool-29282.sock --loop
```

镜像约每 50 秒更新状态，每 10 分钟或达到阶段里程碑同步完整记录。服务器的完整任务标记包含逐文件 SHA-256。最终同步核验全部状态和哈希，再由本地逐组数据重建统计。

[种子清单](manifest/seeds.json) · [冻结配置](config/effective.json) · [数学核验](truth/design.json) · [代码快照](code_snapshot/snapshot.tar.gz)

当前基准按用户更新后的顺序从 12 workers 开始。只有在保留 5 GiB 内存余量的前提下才试 16 workers。所有成功落盘的基准任务使用正式种子，并计入 1000 组。最终并发按完整任务吞吐量选择。
