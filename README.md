# 实验 92 至 98 · 探索与诊断

92 为候选选择，93 为同目标跨描述监督，94 为多视图推理。95、96 的联合训练源码与独立 joint96 分支相同。97 的 app/loss97.py 是逐边附加监督。98 的 cross98.py 和 scan98.py 用于回放与预扫，未启动第 98 组新训练。各子目录需要各自的历史清单、上游模型和数据，不能把同名脚本交叉替换。

## 归档范围

本分支保存历史研究代码。数据、检查点、训练日志、服务器运维脚本及个人设置不随源码发布。目录中的本地路径和命令仅用于说明历史运行方式，缺少的资产需另行准备。不会自动部署或运行。所有分支使用独立快照，原始主分支不受影响。

- [RefCOCO+ 单训 85](https://github.com/wangqiuZGL/lunwen/tree/research/refcocoplus85)
- [RefCOCO 单训 86](https://github.com/wangqiuZGL/lunwen/tree/research/refcoco86-shared-calibration-edge)
- [混训 87 至 91](https://github.com/wangqiuZGL/lunwen/tree/research/mixed91)
- [联合训练 95、96](https://github.com/wangqiuZGL/lunwen/tree/research/joint96)
- [探索 92 至 98](https://github.com/wangqiuZGL/lunwen/tree/research/exploration92-98)

SHA256SUMS 记录本分支归档文件的校验值，可用 sha256sum -c SHA256SUMS 核对。
