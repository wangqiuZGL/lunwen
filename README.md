# 实验 102 · OneRef 中间预训练权重接入检查

仅归档代码。放回 refine-logs 下，依赖现有 85、88、90、91、92、96、98 实验数据与模型和本地 tmp/cpu97 基础文件。需要启用断言的 Python、CPU PyTorch 2.6、Pillow、NumPy、sentencepiece、pycocotools。没有打包模型、图片、标注、逐行预测和本地实验结果。

在 20261222-exp102-oneref 下依次执行 audit102.py、score91.py、score102.py、compare85.py 和 exposure.py 可复算样本交叉、配对验证和抽样统计。compare85.py 还需要 20261212-full-S 的验证清单。依次运行 fetch.py、init102.py、smoke102.py --control 和 smoke102.py 可下载并验证官方权重、提取主干、执行 CPU 对照和单样本前后向。没有训练入口。大文件在 tmp/mrefm102。权重来源为 [OneRef](https://huggingface.co/linhuixiao/OneRef)。请遵循相应模型及数据条款。
