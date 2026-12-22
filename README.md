# 实验 100 · CPU 诊断与 99-hard 训练准备

[实验 100 的脚本、依赖与运行顺序](20261222-exp100-cpu/README.md)。以下保留实验 99 的历史说明。尚无 99-hard 的 GPU 训练成绩。

# 实验 99 · 训练前诊断与受控小试入口

## 同图多对手对照

将同级的 20261222-exp99-followup 一并放入 refine-logs。新增 hard 分组只替换配对行的区域排序项，取同图可用对手中的最小分差，保持 96-P 原采样、原系数及其余损失。推理不增加输入。已完成训练图 CPU 检查，尚无此分组的 GPU 训练结果。

- shared_errors.py 和 rival_selection.py 检查清洗验证集中的共同错误和对手归因。使用标注，只用于分析。
- pair_schedule.py 复算十轮对象配对并比较轮换采样。轮换不在 hard 训练入口中启用。
- 原预扫使用 stream99.py 和 audit_scan.py。独立运行 gradient_scan.py 时写入 grad_standalone.json。完成缓存和配对回放后依次执行 all_rivals.py、hard_rank.py、test_hard_batch.py、test_mass_stability.py。离线复核使用 Python 3.12，依赖本地历史数据与模型。仓库只保留代码和协议。
- pilot99.py cpu --branch hard 只做数据索引、源文件、初始化和采样核验。训练前另用 images 和 probe 检查。训练结果输出到 exp99_hard/P，评估时使用 compare99.py 的 --candidate 指定该目录。显式选择 train 才会执行训练。未实测 GPU 吞吐与精度。

该分支保留 CPU 预扫和候选代码。已完成 512 张训练图的离线检查，未启动新训练。源码检查不代表复现了 GPU 效果。训练及验证使用历史数据和模型，仓库不提供图像、标注、预测缓存或模型权重。

## 布局与依赖

将本分支的 20261222-exp99-review 目录和 [joint96 的 20261221-exp96](https://github.com/wangqiuZGL/lunwen/tree/29b86f3c3592c5e2c44e7e5e47d9d5adc9f20a76/20261221-exp96) 并列置于 refine-logs 目录。protocol99.json 固定 96 的源码摘要、10 轮训练抽样摘要和基线指标。需要 Python、PyTorch、NumPy、Pillow、sentencepiece、pycocotools。训练入口要求与原实验一致的 Linux 和 PyTorch 2.0.0 环境及支持 BF16 的 GPU。

## CPU 检查

- replay.py、map_gate.py、mask_readout.py 在原有清洗验证预测上做离线检查。coverage99.py 检查训练采样。mass.py 诊断权重分布。
- get_scan_images.py 在明确执行时从 COCO 公开源补齐预扫图片，逐张核对 RGB。依赖已固定的实验 98 行号和历史索引，不会自动补齐全量或小试数据。
- gradient_scan.py 支持单图检查。stream99.py 按图缓存 96-P 在原 512 组训练样本上的 CPU 前向结果，audit_scan.py 独立复算。需要原 90、92、96、98 目录中的数据与索引。无参数更新。
- test_pilot99.py 用合成批次检查两个损失。compare99.py --self-test 依赖历史 97 预测，复核配对比较实现。

## 尚未执行的训练对照

pilot99.py 默认不运行任务。cpu 只核对源码、抽样和初始化，images 进一步逐图检查。probe 执行 GPU 前向和反向检查。只有指定 train、分组和轮次才训练。mass 是权重总量约束，rank 是加大原有排序权重。两组均继承 96-P，相同数据、步数和初始权重。输出按分组隔离，保留本地断点，没有远程备份操作。训练后 compare99.py 使用已有的 96-P 做逐图配对验证。
