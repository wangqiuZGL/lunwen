# 实验 85 · RefCOCO+ 单库全量训练

先在 20261212-full-S/tools/full_s100 中查看 run.py 和 train.py。冻结 10 轮后微调 20 轮，按验证集选择微调第 15 轮。20261215-full85 中的 extract85.py、fast85.py 负责特征提取，fit85.py 使用固定主干训练精修头，report85.py 汇总评测。go85.sh 是依赖已有缓存的历史脚本。原始脚本依赖实验 82 的 OneRef 运行环境、分词器、初始化权重、图像和标注。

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

- 20261212-full-S/tools/backup_auxiliary78.py
- 20261212-full-S/tools/full_s100/run.py
