# RefCOCO · 实验 86

本分支独立归档 OneRef-B 共享校准与语义边界精修实验。权重、训练缓存、逐条标注和图像均保存在分支之外。SHA256SUMS 对应私有归档 refcoco86.tar。

## 结果

下表单位为百分比。按验证集 Acc@0.5 选择第 20 轮微调权重。三个精修随机种子共用这个主干，报告单模型指标均值。

|划分|共享校准 Acc@0.5|加精修 Acc@0.5|共享校准 Acc@0.75|加精修 Acc@0.75|共享校准 mIoU|加精修 mIoU|
|---|---:|---:|---:|---:|---:|---:|
|Val|90.2806|90.3267|79.2967|79.9674|80.5184|80.9399|
|TestA|91.9038|91.9451|82.1990|82.6999|82.1952|82.6793|
|TestB|86.9480|87.1639|72.2866|72.6333|76.7027|77.1755|

按图像配对重采样，精修对 Acc@0.5 的增益在三个划分上的 95% 区间均包含零。Acc@0.75 与 mIoU 的增益区间下限均大于零。统计未覆盖主干重训的随机性。metrics85.json 沿用旧脚本的文件名，内容为本次 RefCOCO 结果。

## 恢复与运行

此快照依赖实验 82 的 OneRef 运行代码与分词模型，以及公开 BEiT-3 初始化、RefCOCO UNC 标注和 COCO 2014 图片。需先准备 prepare86.py 引用的目录和配置。运行环境详见 protocol.json。旧实验依赖的源码哈希记录在 pins.json。build86.py 记录了从历史项目生成脚本的过程，仅供追溯。

原任务按 train86.py 完成 10 轮冻结训练，微调首批显存不足。随后用 train86_m16.py 从第 10 轮最佳冻结权重恢复，微调每批 16，累积 12 次，等效批量 192。新任务使用下列流程。请在空输出目录运行，既有实验禁止覆盖。旧任务恢复还需要原始断点、原始 spec.json 和原脚本路径。

```bash
export OMP_NUM_THREADS=2
python prepare86.py
python train86_m16.py --spec spec.json --out training
for split in val testA testB; do ln -s "training/selected_$split" "selected_$split"; done
python extract86.py val,testA,testB
python fast86.py train 256
python fit86.py
python report85.py
```

edge84.py 实现语义边界精修。fit86.py 固定主干，在训练集响应与粗框上训练精修模块及几何对照各 10 轮。仅复算缓存指标时，准备好三个评测缓存、results 和上述 selected 链接后，运行 report85.py 即可。
