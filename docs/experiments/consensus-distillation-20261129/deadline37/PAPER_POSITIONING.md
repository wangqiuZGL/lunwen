# 论文成绩核查与投稿定位（2026-12-02）

任务限定：REC，RefCOCO+，Acc@0.5（不是RES分割mIoU）。下表是原文报告的成绩，不是本项目复现；各行训练数据/预训练设置不同，不能无条件公平排序。

| 方法与设置 | val | testA | testB | 来源 |
|---|---:|---:|---:|---|
| OneRef-B，单数据集 |80.43|86.46|74.26|OneRef表1|
| OneRef-B，混合数据预训练 |86.38|90.38|79.47|OneRef表2|
| Latent-VG，单数据集 |83.18|87.71|76.48|Latent-VG表3|
| Latent-VG，联合RefCOCO/+/g |86.41|90.57|80.59|Latent-VG表3|
| PropVG，无中间预训练行 |83.72|88.00|76.60|PropVG表1|
| PropVG，有中间预训练行 |87.27|90.87|81.26|PropVG表1|
| 本地native21＋ridge |77.0682|尚未评估本方案|尚未评估本方案|deadline37实际复算|

OneRef为NeurIPS2024；Latent-VG与PropVG均为ICCV2025，CVF已核对录用身份。SSVG为IJCAI2026（官方页核对），是主体结构增强与视觉语义一致性验证的必要机制对照；本轮官方PDF访问失败，暂不填数值，不从第三方代理抄表。此为针对性初查，非穷尽2026所有方法。

来源与范围：
- https://arxiv.org/html/2410.08021v2 ：表1/2/15与附录C。OneRef-B单数据集80.43，混合86.38；原论文采用110轮中间预训练和20轮任务迁移，不能将本项目10冻结+20微调称为官方配方。
- https://arxiv.org/html/2508.05123v2 ：表3、方法3；主体共享、多潜在表达与不同属性注入。https://openaccess.thecvf.com/content/ICCV2025/html/Yu_Latent_Expression_Generation_for_Referring_Image_Segmentation_and_Grounding_ICCV_2025_paper.html 核对会议。
- https://arxiv.org/html/2509.04833v1 ：表1、附录C.1；提案与多粒度判别，增加COCO前景标注，不能当仅REC原标注的同监督基线。https://openaccess.thecvf.com/content/ICCV2025/html/Dai_PropVG_End-to-End_Proposal-Driven_Visual_Grounding_with_Multi-Granularity_Discrimination_ICCV_2025_paper.html 核对会议。
- https://ijcai.org/proceedings/2026/104 ：SSVG身份、摘要与结构语义动机。

覆盖记录：4篇目标论文原始来源均有可读证据（4/4）；SSVG本轮数表未处理，不视为已核对。顺序检索与核查，无工作者分派。

## 对当前工作的判断

77.0682只证明小数据开发协议下相对native76.0829提升+.9853pp（多一次前向），以及相对固定双视图76.8080提升+.2603pp（额外训练监督）。它比论文OneRef-B单数据集行低3.3618pp，比混合行低9.3118pp。差距原因尚未分离，不能直接断定某个实现bug或单纯训练不足，也不能以小数据借口声称已达SOTA。

现阶段不足以凭这些结果支持有竞争力的全监督REC新方法论文；有开发工程改善，但新机制、强基线转移、测试泛化均缺证据。无需机械凑两个模块；需要一个区别于已知多候选/验证工作的清晰机制，以及匹配监督、骨干和推理预算的证据。

下一优先级应是核对并恢复作者完整任务权重，在原始评估流程重现接近对应设置的基线，再将冻结规则和已锁定ridge直接测试转移；不能先把77.07当原论文水平继续盲目追加短训。若采用全数据训练，应同初始化、全训练集、数据增强、训练步数、模型选择标准成对比较，并包括等两次前向/同额外监督对照。后续正式评价需覆盖RefCOCO/+/g与testA/B、至少重复训练种子及实测延迟/显存；不保证特定分数或录用。
