# 实验 100　从训练缓存检查空间读出和对手选择

将 20261222-exp100-cpu 与 20261222-exp99-review、20261222-exp99-followup 放在 refine-logs 下。还需联合训练归档中的 [20261221-exp96/app](https://github.com/wangqiuZGL/lunwen/tree/research/joint96/20261221-exp96/app) 及对应历史资产。这里仅归档代码。原图、标注、权重、预测、私有小试包和逐样本结果均不上传。

离线分析使用 Python 3.12、CPU 版 PyTorch 2.6、NumPy、Pillow、sentencepiece 和 pycocotools。数据索引、十轮抽样与 96-P 代码沿用固定哈希。离线脚本依赖本地历史目录结构。

1. 先用实验 99 的 stream99.py 生成原预扫缓存。fit100.py 在训练图缓存上拟合几何对照和局部掩码分布修正头。evaluate100.py 固定训练结果，评估两套清洗验证预测。该修正头未达到继续试验条件。
2. crowding.py 按同类干扰物数量复查历史模型。target.py 只读取历史公开划分汇总和已核对的论文数字。
3. intervention.py 用训练标注做定向干预，输出为本地诊断。sensitivity.py 与 cap_check.py 复查强度和边界。诊断使用真值，不可移作推理方法。
4. prepare_local.py 在本机生成私有的 99-hard 小试包并验证源文件、采样和历史配对评分。包内含 96-P 参考预测，不能公开上传。stage_hard.py 的 check、cpu、images 和 score 不启动模型训练。probe 需要 GPU。只有显式选择 train、指定 --until 2、6、10 才进入对应训练阶段。每阶段结束自动做配对比较。新对照没有全量训练入口。

训练机应使用原 96-P 的 Linux、PyTorch 2.0.0 和支持 BF16 的单卡环境。--assets 指向含 inputs 和 checks 的数据目录，--indices 指向含 pilot.json 和 train_pairs.json 的目录，--base 指向 BEiT-3 通用权重及分词器，--images 指向 COCO 原图目录，--output 指向独立可写目录。按原协议先核对 RGB、采样顺序、显存和梯度。脚本不下载图片，不访问 OSS。
