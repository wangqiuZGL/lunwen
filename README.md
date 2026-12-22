# 实验 99 前的 CPU 诊断代码

本分支只保留研究原型，不包含训练结果或正式模型。未启动 GPU 训练。与实验 96 的原始源码分开保存。

依赖 [实验 96 源码](https://github.com/wangqiuZGL/lunwen/tree/research/joint96)，将本子目录置于项目 refine-logs 下，与历史实验目录同级。预测缓存、检查点、抽样索引、原始图像和标注均不在仓库中。运行依赖 Python、PyTorch、NumPy、SentencePiece、Pillow 和 pycocotools。

- replay.py 和 map_gate.py 用于已有模型的清洗验证集回放。
- coverage99.py 核对训练采样覆盖，mass.py 诊断不同实例获得的定位权重。
- mass_loss.py 为训练损失候选，check_mass.py 为开发检查。gradient_scan.py 仅面向已有训练图像和已有模型，不更新参数。单图检查不代表完整预扫通过。
