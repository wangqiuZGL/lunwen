# 109 本地接入检查

已接入 InstanceVG 官方 REC 配置中的 AQSM、原图像投影和原文本投影的权重加载入口。上游 AQSM 代码保留原实现，仅增加 OneRef 画布填充掩码的接入。原 REC 单查询设计继续输出一个框。

本地入口为 verify109.py。CPU 检查覆盖初始 OneRef 框零差异、有效区域选点、无填充时两条调用路径一致和反向梯度。合成张量测试仍需实际 checkpoint 和真实数据烟测补全。官方 InstanceVG-B 完整权重已在上次服务器任务中校验 SHA-256，并位于 /hy-tmp/exp108/instance.pth。本机向模型站的网络请求超时。

GPU 烟测入口为 python train109.py /hy-tmp/exp107 /hy-tmp/exp108/instance.pth /hy-tmp/exp109/smoke --smoke。通过后可用同一入口在上一轮锁定的 25% 训练集上跑正式对照。服务器续用原生 OneRef 环境和训练记录。
