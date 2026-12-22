import json
from pathlib import Path
data=json.loads(Path('metrics85.json').read_text())
def fmt(x):return ' | '.join(f'{a:.3f}' for a in x)
lines=['# 实验 85 · RefCOCO+ 全量边界精修','',
'2026-12-15，单张 RTX 3090。固定历史共享校准 S 模型（10 轮热身、20 轮微调，按验证集选中微调第 15 轮）。复用原训练清单 120,191 句、16,992 张图，额外训练精修头，未重新训练主干。无翻转、无集成。历史模型和数据集此前已用于研究，结果不属于首次盲测。','',
'## 实验设置','',
'A 为原模型，B 为几何精修，C 为语义边界精修。B 和 C 均为 3,713 参数，输入含粗框、边编号、有效区域。B 将图文响应置零。C 使用共享校准的区域响应，沿四边各取 13 条平行线，每条 12 点。两组均修正画布边界，同时报告只裁边和未裁边的结果。','',
'特征提取批量 256，首批对照后仅训练缓存启用 TF32 矩阵乘法。验证和测试使用 FP32，批量 32，核对原模型逐条 Acc@0.5 判定。头部训练每批 256，AdamW，学习率 0.002，权重衰减 0.001，10 轮每轮 470 次更新。种子 84001、84002、84003 控制精修头初始化与洗牌，配对运行。结果为各次单模型指标的平均，非预测集成。','',
'## 全量结果（%）','','|划分|方案|Acc@0.5|Acc@0.75|框平均 IoU|','|---|---|---:|---:|---:|']
for split,d in data.items():
 for k,n in [('S','A 原模型'),('clip','只裁边'),('geometry','B 几何精修'),('edge_raw','语义精修未裁边'),('edge','C 完整语义精修')]:
    lines.append(f"|{split}|{n}|{fmt(d[k]['metrics'])}|")
lines+=['','## 配对差值（百分点，括号内为 95% 区间）','','先在每条表达上对三次运行的指标取均值，再按整张图配对有放回重采样 5,000 次。区间反映图片抽样波动，未计入主干重新训练的随机性。','','|划分|比较|Acc@0.5|Acc@0.75|框平均 IoU|','|---|---|---:|---:|---:|']
for split,d in data.items():
 for k,n in [('vs_S','C − A'),('vs_geo','C − B'),('vs_clip','C − 只裁边')]:
    r=d['edge'][k]
    lines.append(f'|{split}|{n}|'+('|'.join(f'{x:+.3f} [{lo:.3f}, {hi:.3f}]' for x,(lo,hi) in zip(r['pp'],r['ci'])))+'|')
lines+=['','## 逐次结果','','|划分|种子|B Acc@0.5|C Acc@0.5|C Acc@0.75|C mIoU|C 相对 A 改对 / 改错|','|---|---:|---:|---:|---:|---:|---:|']
for split,d in data.items():
 for seed in [84001,84002,84003]:
    r=d[f'edge_{seed}']
    lines.append(f"|{split}|{seed}|{d[f'geometry_{seed}']['metrics'][0]:.3f}|{fmt(r['metrics'])}|{r['fixed']} / {r['lost']}|")
lines+=['','## 复算与存档','','对应文件包括 train.pt、val.pt、testA.pt、testB.pt、results/、metrics85.json、*_paired.csv 和 experiment85.tar.gz。audit85.py 使用原始标注重建真值并重放权重。go85.sh 为原服务器作业记录，包含当时进程号，勿直接用于新机器。需复用原 S 主干，精修头权重无法单独推理。']
Path('REPORT.md').write_text('\n'.join(lines),encoding='utf8')
