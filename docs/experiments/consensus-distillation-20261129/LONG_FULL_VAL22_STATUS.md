# 已实际启动完整val评估（2026-11-30）

更新2026-12-01：作业已完成，全部预测与日志已下载本地；已告知用户可关机。完整结果及配对分析见[最新决策](DECISION_AND_PLAN_20261201.md)。以下为启动时快照，不代表仍运行。

用户已启动原服务器并授权继续。RTX3090 24GB，初始GPU空闲，数据和final权重完整；复用既有`/usr/local/miniconda3/bin/python`环境，无重新安装。

服务器`--preflight`和64例CPU规则检查通过。实际启动命令：

```bash
cd /hy-tmp/layerwise-20261127
nohup /usr/local/miniconda3/bin/python -u evaluate_long_full_val.py --output long_full_val22 --seconds 1800 > long_full_val22.log 2>&1 < /dev/null &
```

输出目录`long_full_val22/`，日志`long_full_val22.log`。主进程首次观察PID917，另两个同命令Python为DataLoader workers，不是重复作业。最近观察原模型6160/10758条，GPU利用率87%，显存2542MiB；这是运行中快照，不代表后续实时状态。

先评估原模型，再评估两组长训固定末轮；当前没有新增训练作业。首batch冻结部署规则一致性检查已通过，归档逐样本预测重放须每模型评估完才能确认。结果未完成前不得报告新完整val提升。

实际4096训练教师缓存也已取回：1248接受教师、2848回退原框；回退中983条原框IoU<0.5，接受教师中278条IoU<0.75。说明错误框锚定/不精细教师值得消融，但不是长训退化因果结论。缓存SHA256及计数见`results/cross_view_ablation_20261130/train4096_anchor_risk.json`。不再用校准512条数据替代真实训练4096统计。

下一步：收取全部完整val输出，核对重放、配对统计及Acc75/mIoU，再决定最小训练消融。不要再次启动同名评估，也不要与新训练争用此GPU。
