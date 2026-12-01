# 三组双种子质量门控训练已实际启动

用户于2026-12-01提供临时服务器并授权训练。3090 24GB，torch2.0.0+cu118；原空白50GB磁盘，已从OSS恢复代码/原检查点/教师缓存/分割清单/图片。仅提取4526张train/dev所需图片。认证信息不入库。

原检查点SHA256为3936d928c0bd747582706abfbe8dea77c4ef9ca09df517f22fa8d4452cccb9e6，与此前一致。

环境恢复期间原始导入缺少pycocotools与torchmetrics，均已安装解决；最终import eval通过。三个配置的两步GPU检查quality_smoke23已completed，原模型预测重放通过，候选KD非零，梯度有限。CPU检查不能替代此GPU检查。

主任务：`/hy-tmp/layerwise-20261127/run_quality_routed23.sh`，状态`quality_routed23.status`，训练日志`quality_routed23.log`。真实首批日志native seed42已step64/1024，loss2.8679、梯度范数5.4559；GPU89%、4829MiB。此为启动快照，不是实时状态或效果结论。

三组native/accepted_only/strict_quality，seed42/43，各1024步，原固定4096train/2048dev，batch16 FP32，仅最后两编码层和定位头更新。禁止用开发最佳步选模型。

按DECISION_AND_PLAN_20261201.md预设门槛，两个种子平均Acc50至少+0.3pp、每seed不负，且Acc75/mIoU不同时跨两seed退化的候选，才自动在完整val与同训练native比较。都不通过则跳过完整val，不浪费额外GPU。全流程只访问train与val，不读test。

训练及可能的fullval结束后，脚本打包权重和记录并上传`oss://datasets/experiments/layerwise_20261127/quality_routed23_records.tar.gz`。备份成功状态为completed_backed_up；不删除原文件、不自动关闭服务器、不排其他实验。

预计主训练约30—40分钟；有候选进入fullval则另需约10—15分钟，备份另计。恢复时间不属于训练计时。代码已开始运行，不要重复启动同名任务。
