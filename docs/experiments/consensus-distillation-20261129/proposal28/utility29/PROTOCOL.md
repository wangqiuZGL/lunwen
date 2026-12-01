# Utility28候选采集与utility29决策器验证

2026-12-01，用户授权当前SSH服务器。临时磁盘重置，但conda环境保留；从OSS恢复bootstrap、native末轮权重、完整训练标注和图片。原模型hash3936d928...，部署native末轮hash69ef2da3...，与既有full-val记录一致。首16条归档开发预测重放误差0。

冻结native epoch30（无新骨干训练）。从完整official train按图像排除原20%训练图3399张和native续训样本的3518张，余10075张。每图用固定image字符串seed选一个表达，先分组再生成候选，不按GT成败采样。训练5037、校准3023、诊断2015，均按图像隔离。只做原/翻转两次前向，保存原框、翻转框、相对分数、有效边界、GT和元信息，不缓存大型视觉特征。

候选脚本collect_utility28.py源自已验证采集入口，加载原检查点后严格核对native全部core键与epoch30并覆盖；归档replay失败立即停。数据集仅official train，变换固定val式384resize+pad，无test读取。训练GT用于事后标注，不用于候选选择。

采集状态utility28.status，数据utility_train28/，备份oss://datasets/experiments/layerwise_20261127/utility28_records.tar.gz。仅GPU推理，结束即空闲，不自动关闭实例。

CPU比较脚本fit_utility29.py，在训练组的原规则未决冲突上拟合，校准组只选阈值，诊断组只评估。17维特征与此前一致。

- Ridge直接拟合Δcorrectness，固定lambda10；验证在相同输入与L2下，它与两个linear unary回归之差严格等价。
- 两个logistic unary正确率预测，差作为效用，seed42/43/44。
- harm/neutral/rescue三分类softmax，P(rescue)-P(harm)作为效用，seed42/43/44。
- 两种logistic各另报告3seed平均概率集成；共9策略，每个候选阈值固定0/.05/.1/.2，共36策略。
- Logistic均500次全批Adam lr.01，无开发早停；固定逐系数L2系数10/n_fit，bias不正则。不同似然损失不是完全相同的优化问题，不能把差异自动归因于标签分解。

校准目标事件：P(切换且flip错 | 原框正确且原规则未决)。风险预算预注册0.10，仅针对这类未决正确原框，不是全数据10%误差，更不是“切换样本10%错”。每图一个表达；Clopper-Pearson单侧上界，alpha=.05/36控制有限策略族，假设校准图像独立且与部署符合交换性。不能将其无条件宣称为分布变化下保证。

每策略选满足上界<=.10、至少10切换且净纠错>0的阈值；若无可行者，确定性不新增切换。阈值及权重先写locked_policies.json，再评估诊断集，不用诊断选方法。

训练最低64rescue/64harm、校准32/32；不足则只报数量，不勉强拟合。诊断低于64/64时明确标记统计规模不足。所有阈值、模型、种子和风险预算均在新候选GT结果读取前固定。

开始真实拟合前做了1200条人工合成数据的端到端管道检查，训练/校准/诊断隔离、9策略、风险校准、线性等价断言均执行通过；这是软件检查，不是实际实验结果。
