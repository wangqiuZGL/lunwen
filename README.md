# 实验 103　OneRef 中间预训练对照

此目录放在 refine-logs 下。复用实验 96-P 和 102 的 CPU 对照、历史训练顺序、模型、训练循环、验证实现和初始化校验。额外依赖 90 的清洗数据，92 的训练索引，tmp/cpu97 的 BEiT-3、分词器和首组训练图，以及 tmp/mrefm102 的主干权重。请参阅 [OneRef 模型来源](https://huggingface.co/linhuixiao/OneRef)。源代码归档不含数据、权重、逐样本输出或服务器凭据。

## 执行次序

1. 本地 CPU 用 Python 3.11+、PyTorch 2.6、Pillow、NumPy、sentencepiece、pycocotools。执行 prepare103.py，核查全部十轮顺序，检查实际 4 句配对梯度并保存 448 位置插值后的主干与初始可训练参数。CPU 梯度采用按句重算的链式法则，以减小内存需求。
2. 执行 bundle103.py 构建 tmp/exp103 与独立的本地压缩包，运行 python tmp/exp103/run103.py check。包不含原图。images103.py --root tmp/exp103 --local . 可导入已有图像。添加 --fetch 可用 requests 从公开来源补足。已知 RGB 摘要逐张核对。训练服务器如已有文件可直接提供 images 目录。
3. 服务器沿用实验 96 的 Linux、PyTorch 2.0.0+cu118、NumPy、Pillow、sentencepiece 和 pycocotools。run103.py images 核查 7,446 张图片。run103.py probe 用 GPU 执行全批次反向，训练入口自带同样检查。run103.py 2 到第 2 轮停止，参数 6 和 10 分别续到目标轮数。pilot.sh 是本次服务器的具体路径及锁定摘要，重新打包后如有差异需先检查来源与数值，不要复用旧断点。使用前确保 M103 输出目录独立、GPU 空闲。
4. 仅将 M103 下的本次结果取回本地。执行 compare103.py 可将 96-P 与自身比较，执行 compare103.py --folder <本地M103目录> --through 2 可做配对复算。后续同理选择 6 或 10。旧程序仅用于提供未修改的模型及训练函数，不执行原来的实验启动脚本。
5. 如果训练第 6 轮的排除同图验证宏平均增量非正，则停止。第 10 轮由 compare103.py 的 passed 函数按事先固定的规则判断。训练结果不能直接当作实验 91 的增益，更不能据此声称达到了 DeCo-B。

只在受信任的工作目录运行。CPU 和 GPU 预检均需开启 Python 断言。模型只存可训练参数及来源锁，恢复前必须先重建冻结主干。

## 两个 PyTorch 版本的初始值

相同种子下，2.0.0 与 2.6.0 初始可训练参数的最大分量差约为 1.49×10⁻⁸。服务器用 verify_native.py 复算 96-P 无更新四句损失 7.853808879852295，辅助项也逐一相等。GPU 入口保留 2.0.0 的原生初始化，校验完整可训练状态摘要和跨版本误差上限，原主干来自独立校验的 init448.pt。服务器实际取图使用同一 COCO 桶的 us-east-1 端点，并从已验证的本地副本补齐，最终逐张核对解码摘要。
