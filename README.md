# 实验 87 至 91 · 混训与全量模型

87 至 89 为数据准备、权重检查与先导实验。90 和 91 各自保留 app 下的配置与源码，主入口为 start90.py 和 start91.py。core91.py 是实验 91 实际训练和分阶段精修逻辑。90 冻结 2 轮再微调 8 轮，91 冻结 10 轮再微调 20 轮。精修头在固定主干后单独训练。需要历史运行环境、配置清单和训练数据。

## 归档范围

本分支保存历史研究代码。数据、检查点、训练日志、服务器运维脚本及个人设置不随源码发布。目录中的本地路径和命令仅用于说明历史运行方式，缺少的资产需另行准备。不会自动部署或运行。所有分支使用独立快照，原始主分支不受影响。

- [RefCOCO+ 单训 85](https://github.com/wangqiuZGL/lunwen/tree/research/refcocoplus85)
- [RefCOCO 单训 86](https://github.com/wangqiuZGL/lunwen/tree/research/refcoco86-shared-calibration-edge)
- [混训 87 至 91](https://github.com/wangqiuZGL/lunwen/tree/research/mixed91)
- [联合训练 95、96](https://github.com/wangqiuZGL/lunwen/tree/research/joint96)
- [探索 92 至 98](https://github.com/wangqiuZGL/lunwen/tree/research/exploration92-98)

SHA256SUMS 记录本分支归档文件的校验值，可用 sha256sum -c SHA256SUMS 核对。

## 与历史环境的区别

以下脚本中，原 OSS 位置已替换或自动传输入口已停用。历史启动前检查可能依赖原文件校验值。部分历史脚本引用未收录的运维工具，直接启动可能失败。模型和损失函数未改动。

- 20261218-full90/app/backup90.py
- 20261218-full90/app/start90.py
- 20261218-full91/app/backup91.py
- 20261218-full91/app/start91.py
