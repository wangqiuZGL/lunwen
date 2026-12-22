# 实验 101 · CPU 机制检查代码

独立归档，不改动训练分支。代码依赖本机已有实验 90 的清洗索引、91 的模型及精修头和三库验证存档、BEiT-3 分词器、PyTorch、Pillow、NumPy、sentencepiece。目录放在 refine-logs 下。只归档代码，不包括权重、图片、标注、逐行预测及训练产物。

按 prepare.py、run.py、matches.py、transfer.py、analyze.py、audit.py 的顺序执行。第一步在缺图时从公开 COCO 来源获取固定图片，其他步骤完全离线。可用 run.py --check 先核对四张图。

训练信号检查还需要实验 98 的抽样顺序、96 的代码和 99 的本地训练缓存。依次执行 train_probe.py、direction.py、coverage96.py。cross_loss.py 是独立研究原型，未集成进训练，不代表已取得改进。不要把依赖标注选取描述的机制检查用于正式推理。
