"""Build the local evidence table after transfer verification."""
from pathlib import Path
import json
from statistics import mean
R=Path(__file__).resolve().parent/'result'
get=lambda k:json.loads((R/k).read_bytes())
assert get('local_check.json')['verified']
s=get('effects98.json')
m=s['all']['macro']
lines=['# 实验 98 交叉回放与训练集预扫','',
'本次没有更新模型参数。P 指实验 96-P，R 指 97-R，均取第 10 轮。组合名从左到右分别表示初始框、校准响应图、精修头的来源。PPP 和 RRR 用于确认原始结果，其余六组仅用于诊断。混用两份编码结果不属于单模型提效。','',
'## 八种组合的定位结果','',
'百分比为验证集准确率，主门槛为交并比 0.5，严格门槛为 0.75。三库等权，净收益与差值的单位为百分点。','',
'|组合|RefCOCO|RefCOCO+|RefCOCOg UMD|常规均值|严格均值|常规精修净收益|',
'|---|---:|---:|---:|---:|---:|---:|']
for k,v in m.items():
    x=[a[k]['acc50'] for a in s['splits'].values()]
    assert abs(mean(x)-v['acc50'])<1e-6
    lines.append('|'+k+'|'+''.join(f"{y:.3f}|" for y in x+[v['acc50'],v['acc75'],v['net50']]))
lines+=['','## 从 96 换到 97 时各部分的影响','',
'从 PPP 到 RRR，一次只换一项，共有六种顺序。对每一项在六种顺序中的变化取均值，使三项之和等于总差值。区间按 2,566 个图像组跨库配对重采样 5,000 次。区间不包括换种子训练的变化。换初始框也会改变精修头的采样位置和计算净收益的起点。','',
'|替换内容|最终常规准确率差|精修净收益差|有同类标注的净收益差|未发现同类标注的净收益差|',
'|---|---:|---:|---:|---:|']
def fmt(z):
    return f"{z[0]:+.3f} [{z[1]:+.3f}, {z[2]:+.3f}]"
for key,title in [('box','初始框'),('map','响应图'),('head','精修头'),('total','合计')]:
    arr=[fmt(s[g]['effects'][key][t]) for g,t in [('all','acc50'),('all','net50'),('rival','net50'),('other','net50')]]
    lines+=['|'+title+'|'+'|'.join(arr)+'|']
lines+=['','### 固定框与响应图，仅换精修头','',
'|换头方向|常规准确率差|严格准确率差|平均交并比差|',
'|---|---:|---:|---:|']
for key in ('PPR-PPP','PRR-PRP','RPR-RPP','RRR-RRP'):
    z=s['all']['effects'][key]
    lines.append('|'+key+'|'+'|'.join(fmt(z[t]) for t in ['acc50','acc75','miou'])+'|')
lines+=['','## 训练集预扫','',
'取实验 96 第 1 轮顺序中最先出现的 512 张不同配对图，每张四句，用 96 末轮权重前向。原模型看过这些训练图，只能检验信号覆盖，不能估计验证集增益。','',
'2,048 句中初始框未达标 123 句，满足基本条件 122 句。直接减弱同类竞争区域后有 74 句广义交并比增加，9 句跨过常规门槛。控制组要求从图中所有已标注框以外的有效位置，在相同距离带减掉等量的注意力。只有 22 句能匹配，9 句跨线样本全部被排除。','',
'只有 5 张图的 5 句产生正权重，占全部配对句 0.24%，没有一例正权重达到 0.01。预设要求至少 5% 且覆盖 50 张图。该条件未满足，没启动 10 轮训练。这里的零跨线只针对能匹配的 22 句。','',
'## 可复核文件','',
'[预先写下的方案](../EXPERIMENT_PLAN.md) · [回放结果](summary98.json) · [分解和区间](effects98.json) · [预扫结果](scan98.json) · [本地核验](local_check.json)']
(R/'RESULTS.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
print('\n'.join(lines[:32]))
