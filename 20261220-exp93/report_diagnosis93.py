"""Validate and document the post hoc checks without using test examples."""
import json,statistics
from pathlib import Path
dst=Path(__file__).resolve().parent/'pilot_results'
read=lambda file:json.loads((dst/file).read_bytes())
summary=read('diagnosis_summary.json')
details=summary['val']
stats=list(details.values())
pairs=read('diagnosis_pairs.json')['all']
edge=read('diagnosis_edge.json')
assert len(stats)==len(edge)==3 and sum(v['n'] for v in stats)==24554
assert all(v['F_replay_flip']==0 and v['reproducibility']<1e-4 for v in stats)
assert pairs['F']['n']==sum(v['same']['n'] for v in stats)==991
def metric(name,col):
    return statistics.mean(v['metrics'][name][col] for v in stats)
def edge_metric(name,col):
    return statistics.mean(v[name][col] for v in edge.values())
def line(key,name):
    changes=[sum(v['metrics'][key][j] for v in stats) for j in ('fix','harm')]
    return f"|{name}|"+'|'.join(f"{v['metrics'][key]['acc']:.3f}" for v in stats)+f"|{metric(key,'acc'):.3f}|{metric(key,'acc75'):.3f}|{metric(key,'miou'):.3f}|{changes[0]} / {changes[1]}|"
t=summary['train']['F']
miss=t['miss']
m=t['already_hit']
L=['# 实验 93 失败原因核查','',
'使用 91 末轮和 93 F 末轮在同一台 RTX 3090、相同混合精度、微批量 16 下对齐前向，三库 24,554 条清洗验证句，顺序与缓存相同。F 回放与原记录的对错差异为 0 条。未更新权重，未访问测试图。下列替换用于定位问题，不能选出一行当作正式模型成绩。','',
'## 1. 相同条件下，移除不同部件有什么影响','',
'P 代表空间权重，V 代表每个位置的视觉特征。低秩适配指主干最后四层的新增参数。关闭某一残差保留其余已训练路径，各行均使用 84001 精修头。关闭操作是推理期诊断，未分别重训。','',
'|条件|RefCOCO|RefCOCO+|RefCOCOg|三库均值|严格准确率|平均交并比|比同精度 91 改对 / 改错|',
'|---|---:|---:|---:|---:|---:|---:|---:|']
for key,name in [('original','91 原记录'),('base','91 同精度'),('F','93 F 完整'),('F_space_base_value','F 的 P 和边缘响应，91 的 V'),('base_space_F_value','91 的 P 和边缘响应，F 的 V'),('LoRA_only','F 仅保留低秩适配'),('F_no_space_residual','F 关闭空间残差'),('F_no_value_residual','F 关闭特征残差')]:
    L.append(line(key,name))
L+=['',f"同精度 91 相对原记录为 {metric('base','acc')-metric('original','acc'):+.3f} 点。F 对同精度 91 为 {metric('F','acc')-metric('base','acc'):+.3f} 点。普通准确率要求预测与真框交并比至少 0.5，严格准确率要求至少 0.75。差值未做多重比较校正。",'','## 2. 固定粗框，验证边缘响应是否影响精修','',
'|条件|普通准确率|严格准确率|平均交并比|','|---|---:|---:|---:|']
for key,label in [('base_coarse','91 同精度粗框'),('base','91 同精度精修'),('F_coarse','F 粗框'),('F','F 精修')]:
    L.append('|'+label+'|'+'|'.join(f'{metric(key,c):.3f}' for c in ('acc','acc75','miou'))+'|')
for key,label in [('old_map_base_box','91 同精度粗框 + 91 历史响应'),('old_map_F_box','F 粗框 + 91 历史响应')]:
    L.append('|'+label+'|'+'|'.join(f'{edge_metric(key,c):.3f}' for c in ('acc','acc75','miou'))+'|')
L+=['',f"保持 F 粗框与精修头固定，只换回历史 91 的空间响应，严格准确率变化 {edge_metric('old_map_F_box','acc75')-metric('F','acc75'):+.3f} 点。该诊断借用第二个模型的缓存，含精度影响。上表同时给出 91 自身换图的对照。不能用真值选择修正框。",'','## 3. 同类对象错选能否逆转','',
'固定 91 原粗框选择了另一个同类物体的 991 条。A 为正确目标，B 为被选中的同类物体。用真实掩码在 48 网格去掉重叠区，再降到 24 网格汇总实际参与框回归的权重。A 占比按 A / (A+B) 计算，背景未计入。只用于推理后的诊断。','',
'|条件|A 占比中位数|A 权重高于 B|从 B 翻到 A|从 A 翻到 B|A 占比低于 5%|','|---|---:|---:|---:|---:|---:|']
for key,label in [('91bf16','91 同精度'),('LoRA','仅低秩适配'),('F','F 完整')]:
    v=pairs[key]
    L.append(f"|{label}|{100*v['median']:.3f}%|{v['dominates']}|{v['cross_up']}|{v['cross_down']}|{v['near_zero']}|")
L+=['','## 4. 实际训练信号','',f"F 两轮共 11,352 个同目标句对位置。通过教师筛选 703 次，已有 {m['n']} 次较弱句也能正确定位。真正涉及未命中的有 {miss['n']} 次，按训练行与句下标去重为 {miss['unique_q']} 项，共 {miss['unique_images']} 张图。仅 {t['steps_with_misses']} / 1,420 步包含此类配对。该计数不保证每条都是错对象。",'',
f"在未命中的句对中，直接借参考句 P 能使 {miss['p_ok']} 次命中，借 V 能使 {miss['v_ok']} 次命中，均未命中 {miss['neither']} 次。属于训练中借助已知正确句的测量，不代表单句泛化。F 和 E 的额外损失只交换同目标张量，四句中的另一物体未作为直接负例。原掩码和框损失仍在全部训练句上发挥作用。",'',
'## 证据','',
'[逐库指标及训练信号](diagnosis_summary.json) · [目标权重](diagnosis_pairs.json) · [固定粗框对照](diagnosis_edge.json) · [原始三组结果](实验93小试结果.md)']
(dst/'实验93追加诊断.md').write_text('\n'.join(L)+'\n',encoding='utf8')
print('\n'.join(L[9:37]))
