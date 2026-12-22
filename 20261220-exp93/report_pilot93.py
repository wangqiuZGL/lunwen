"""Rebuild the Chinese pilot report after all three signed-off runs, local files only."""
from pathlib import Path
import json
import hashlib

root=Path(__file__).resolve().parent
dst=root/'pilot_results'
def read(name):
    return json.loads((dst/name).read_bytes())
def interval(z):
    lo,hi=z['ci95']
    return f"{z['gain']:+.4f} [{lo:+.4f}, {hi:+.4f}]"
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
scan=read('scan.json')
arms='BFE'
titles={'B':'公共基线','F':'按定位收益分配','E':'两项等权'}
s={k:read(f'pilot-{k}/val2.json') for k in arms}
a={k:read(f'audit-{k}.json') for k in arms}
pairs={k:read('F_vs_'+k+'.json') for k in 'BE'}
cases=read('cases93.json')
assert (dst/'pilot.exit').read_text().strip()=='0'
assert all(sha(root/'app93'/k)==v for k,v in scan['protocol']['code'].items())
for k in arms:
    assert s[k]['identity']['protocol']==scan['protocol']
    assert a[k]['files']['val2.json']==sha(dst/f'pilot-{k}/val2.json')
    assert s[k]['schedule']==a[k]['schedule']==s['B']['schedule']
    assert s[k]['macro']==a[k]['macro']
    assert s[k]['identity']['scan']==sha(dst/'scan.json')
    assert sum(v['updates'] for v in a[k]['epochs'])==1420
for k in 'BE':
    assert pairs[k]['arms']==['F',k]
    assert abs(s['F']['macro']['acc50']-s[k]['macro']['acc50']-pairs[k]['left_minus_right']['gain'])<1e-7
    assert pairs[k]['left']['macro']==s['F']['macro']
    assert pairs[k]['right']['macro']==s[k]['macro']
    assert not all(pairs[k]['pilot_checks'].values())
out=['# 实验 93 · 20% 小试复盘','',
'**结论为未通过，不进入全量训练。** F 相对 91 低 0.081 个百分点，相对公共基线 B 低 0.008 个百分点。F 的高精度定位指标也没有达到保护要求。','',
'本轮执行到三组各两轮和配对比较为止。未运行公开测试。下表是三库清洗验证的单句定位正确率，IoU 为预测框与真框交并比。Acc50 和 Acc75 分别要求 IoU 至少达到 0.5 和 0.75。每个库权重相同。','',
'|组|RefCOCO|RefCOCO+|RefCOCOg|Acc50 均值|Acc75 均值|相对 91 的 Acc50 差及 95% 区间|',
'|---|---:|---:|---:|---:|---:|---|',
'|91 第 20 轮、精修头 84001|91.025|85.190|85.239|87.151|75.897|参照|']
for k in arms:
    m=s[k]['macro']
    row='|'.join(f"{d['acc50']:.3f}" for d in s[k]['splits'].values())
    out.append(f"|[{k} {titles[k]}](pilot-{k}/val2.json)|{row}|{m['acc50']:.3f}|{m['acc75']:.3f}|{interval(s[k]['paired_vs_91'])}|")
out+=['','[F − B](F_vs_B.json) 为 '+interval(pairs['B']['left_minus_right'])+' 个百分点。[F − E](F_vs_E.json) 为 '+interval(pairs['E']['left_minus_right'])+' 个百分点。区间按 2,566 个跨库 RGB 图组配对重采样 10,000 次，只有一个训练种子，不能代表多种子方差。','',
'## 为什么停止','',
'预定标准是 F 相对 91 至少 +0.40、相对 B 至少 +0.20 且区间下界大于零、相对 E 至少 +0.10。另要求 RefCOCO+ 和 g 同时提高、各库回落不超过 0.15、Acc75 降幅不超过 0.20 个百分点。仅 F 相对 91 的表现就未过关。','',
'|组|相对 91 改对 / 改错|原 1,019 条错对象中纠正|同类错选新增|有效句对呈现次数|额外损失非零的更新次数|两轮实际训练时间，分钟|',
'|---|---:|---:|---:|---:|---:|---:|']
for k in arms:
    d=s[k]['splits'].values()
    t=a[k]['epochs']
    count=lambda key:sum(z[key] for z in d)
    out.append(f"|[{k}](audit-{k}.json)|{count('fixed')} / {count('broken')}|{sum(z['strata']['wrong'][1] for z in d)}|{count('same_new')}|{sum(z['eligible'] for z in t)}|{sum(z['active_batches'] for z in t)} / 1420|{sum(z['sec'] for z in t)/60:.2f}|")
out+=['','原错选分组由 91 粗框固定。新增同类错选按两次精修输出比较，分母与固定错选组不同，不能相减。B 只记录有效对，不加交叉损失。各组抽样顺序完全相同，模型更新后各自的教师资格会变化。','',
'## 单句预测改变了多少','',
'|比较|改对|改错|对错翻转中，右侧模型 IoU 在 0.45 至 0.55|两模型预测框 IoU 中位数|四坐标最大偏移中位数，384 画布像素|',
'|---|---:|---:|---:|---:|---:|']
for name,v in cases.items():
    out.append(f"|{name.replace('_',' 相对 ')}|{v['fixed']}|{v['broken']}|{v['near_reference']} / {v['changed']}|{v['median_pair_iou']:.4f}|{v['median_largest_coordinate_change_px']:.2f}|")
out+=['','[对齐记录](cases93.json)显示 F 与 B 的变化集中在定位合格线附近。F 两轮共 703 次合格句对呈现，其中原句 IoU 不到 0.5 的只有 294 次，占 11,352 次同目标句对呈现约 2.59%。这能解释纠错监督稀疏的风险，但无法从本轮分离训练饱和、冻结回归器和模型结构各自的影响。不能将这次结果外推为全量训练一定无效。','',
'## 运行条件与证据','',
'- RTX 3090，三组均从同一 91 权重起步。训练使用 20% 清洗训练池，4,880 图，每轮 22,710 句、710 步，有效批量 32，微批量 16，种子 93001。91 主干原先见过完整清洗训练池。当前成绩不可直接对比公开八项平均。','- [预扫](scan.json)使用训练集 512 张图，1,024 对中 55 对合格，涉及 52 张图。空间主导 10 对，特征主导 34 对，达到启动条件。','- 初次预扫遇到旧版 PyTorch 不支持 BF16 双线性上采样，未更新参数。仅将上采样转换为 FP32，重新预扫，三组采用相同代码和 BF16 混合精度。历史 91 参照为已保存结果，最严格的机制比较是同条件 F 与 B、E。','- [运行日志](pilot.log)和三组的核验文件记录配置、结果、训练时间与断点摘要。权重仅在实例的 /root/exp93/pilot-B、pilot-F、pilot-E 的 latest.pt 中，恢复还需要 91 基础权重。未使用 OSS，未上传 GitHub。']
(dst/'实验93小试结果.md').write_text('\n'.join(out)+'\n',encoding='utf8')
print('\n'.join(out[6:14]))
