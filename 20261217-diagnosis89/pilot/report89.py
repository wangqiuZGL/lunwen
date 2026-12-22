import json,math,hashlib
from pathlib import Path
here=Path(__file__).resolve().parent
p=here/'result'
a=here.parents[1]/'20261217-mixed87/launch/runs/mixed20_S_box_87001'
def read(f):return json.loads(f.read_text())
meta=read(p/'identity.json')
done=read(p/'done.json')
assert done['epochs']==2 and done['updates']==1434
assert hashlib.sha256(json.dumps(meta,sort_keys=True,separators=(',',':')).encode()).hexdigest()==done['id']
assert hashlib.sha256((a/'history.json').read_bytes()).hexdigest()==meta['reference']
assert hashlib.sha256((here/'pilot89.py').read_bytes()).hexdigest()==meta['script']
assert 'EXIT 0' in (here/'status89').read_text()
hist=read(p/'history.json')
baseline=[x for x in read(a/'history.json') if x['stage']=='full'][:2]
results=read(p/'comparison.json')['epochs']
assert len(hist)==len(results)==2
names={'val_refcoco_unc':'RefCOCO','val_refcocoplus_unc':'RefCOCO+','val_refcocog_umd':'RefCOCOg UMD'}
lines=['# 实验 89 与 A 组同轮对比','',
'两组复用 A 组第 2 轮冻结权重，按相同顺序训练，每轮 22,933 条，物理批量 16。A 组每 12 批更新一次，89 每 2 批更新一次。两者均用原 8 轮余弦学习率曲线的前两轮。结果为共享校准主干的清洁验证集成绩，未加入精修。差值为 89 减 A 的百分点。','']
for metric,label in [('acc50','Acc@0.5'),('acc75','Acc@0.75'),('miou','框平均交并比')]:
 lines+=['## '+label,'','|微调轮次|验证集|A 组（%）|实验 89（%）|差值（百分点）|','|---:|---|---:|---:|---:|']
 for i,(old,new,d) in enumerate(zip(baseline,hist,results),1):
  assert old['epoch']==new['epoch']==d['epoch']==i and new['total_updates']==717*i
  assert math.isclose(new['lr'][0],3e-5*.5*(1+math.cos(math.pi*(i-1)/8)))
  x=y=0
  for k,s in names.items():
   assert old['val'][k]['n']==new['val'][k]['n']
   u,v=old['val'][k][metric],new['val'][k][metric]
   assert [u,v,v-u]==d['metrics'][k][metric]
   x+=u/3;y+=v/3
   lines.append(f'|{i}|{s}|{u:.2f}|{v:.2f}|{v-u:+.2f}|')
  lines.append(f'|{i}|三库等权平均|{x:.2f}|{y:.2f}|{y-x:+.2f}|')
  if metric=='acc50':
   assert math.isclose(y-x,d['macro_acc50'][2])
   print(i,x,y,y-x)
 lines+=['']
lines+=['仅比较相同训练轮次下的收敛速度。不同有效批量对应不同优化器更新次数，不能据此推断最终上限。']
(here/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')

