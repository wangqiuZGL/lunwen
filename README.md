# 实验 95 与 96 · 联合训练小试

95 由 train.py 驱动。96-P 使用 20261221-exp96/app/run96.py 和 model96.py，继承 model95.py 的成对监督。两组均为三库 20% 数据的 10 轮小试。训练源码已与本地运行记录中保存的 Python 文件比对。原运行依赖 448 像素输入、BEiT-3 权重、分词器、真实掩码与固定抽样清单。

## 归档范围

本分支保存历史研究代码。数据、检查点、训练日志、服务器运维脚本及个人设置不随源码发布。目录中的本地路径和命令仅用于说明历史运行方式，缺少的资产需另行准备。不会自动部署或运行。所有分支使用独立快照，原始主分支不受影响。

- [RefCOCO+ 单训 85](https://github.com/wangqiuZGL/lunwen/tree/research/refcocoplus85)
- [RefCOCO 单训 86](https://github.com/wangqiuZGL/lunwen/tree/research/refcoco86-shared-calibration-edge)
- [混训 87 至 91](https://github.com/wangqiuZGL/lunwen/tree/research/mixed91)
- [联合训练 95、96](https://github.com/wangqiuZGL/lunwen/tree/research/joint96)
- [探索 92 至 98](https://github.com/wangqiuZGL/lunwen/tree/research/exploration92-98)

SHA256SUMS 记录本分支归档文件的校验值，可用 sha256sum -c SHA256SUMS 核对。
