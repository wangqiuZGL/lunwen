"""Local verification and summary of the archived R run. CPU only."""
import os,sys,json,hashlib
from pathlib import Path
os.environ['CUDA_VISIBLE_DEVICES']=''
p=Path(__file__).resolve().parent
d=p/'app'
r=p/'result'
sys.path.insert(0,str(d))
from compare97 import compare,read,decide,VAL,mean
assert (r/'R.exit').read_text().strip()=='0'
file=r/'exp97-R-final.tar.gz'
assert hashlib.sha256(file.read_bytes()).hexdigest()==(r/(file.name+'.sha256')).read_text().split()[0]
saved=read(r/'compare_R_vs_reference.json')
args=[read(d/name) for name in ('images96.json','protocol96.json','valwh97.json')]
t={}
for e in (2,6,10):
    a=compare(d/'reference',r/'R',e,*args)
    remote=saved['results'][str(e)]
    assert a['splits']==remote['splits'] and a['diagnostics']==remote['diagnostics']
    for k in a['delta']:
        assert abs(a['delta'][k]-remote['delta'][k])<1e-6
        assert all(abs(x-y)<1e-6 for x,y in zip(a['ci95'][k],remote['ci95'][k]))
    t[e]=a
assert decide(t)==saved['gate']
s=t[10]
print('Gate',saved['gate'])
lines=['# 实验 97-R 与 96-P 同轮次对比','',
       '两组使用相同的 20% 三库混合训练划分、种子和十轮采样顺序。下表的准确率单位为百分比，差值单位为百分点，均按未舍入分数计算。','',
       '## 常规定位准确率，交并比至少 0.5','',
       '|轮次|96-P|97-R|差值|差值的 95% 区间|',
       '|---|---:|---:|---:|---:|']
def row(k,x,y,ci=None):
    q=f'|{k}|{x:.3f}|{y:.3f}|{y-x:+.3f}|'
    if ci is not None:q+=f'[{ci[0]:+.3f}, {ci[1]:+.3f}]|'
    lines.append(q)
for e,z in t.items():
    row(e,z['left']['acc50'],z['right']['acc50'],z['ci95']['acc50'])
lines+=['','## 第 10 轮各验证集','',
        '|验证集|96-P|97-R|差值|97 新答对的描述|97 新答错的描述|',
        '|---|---:|---:|---:|---:|---:|']
for name,k in zip(('RefCOCO','RefCOCO+','RefCOCOg UMD'),VAL):
    item=s['splits'][k]
    row(name,item['old'],item['new'])
    lines[-1]+=f"{item['fixed']}|{item['hurt']}|"
lines+=['','## 第 10 轮辅助指标','',
        '|指标|96-P|97-R|差值|差值的 95% 区间|',
        '|---|---:|---:|---:|---:|']
for k,name in [('acc75','严格准确率，交并比至少 0.75'),('miou','平均交并比')]:
    row(name,s['left'][k],s['right'][k],s['ci95'][k])
row('小目标严格准确率',*s['small75'],s['ci95']['small75'])
def stages(key):
    return [100*mean(s['diagnostics'][k][i][key]/n for k,n in zip(VAL,(9994,9899,4661))) for i in range(2)]
row('疑似选错同类对象率，越低越好',*stages('wrong_same'),s['ci95']['wrong_same_rate'])
lines+=['','## 第 10 轮精修前后','',
        '|指标|96-P|97-R|差值|',
        '|---|---:|---:|---:|']
for k in ('50','75'):
    before=stages('coarse'+k)
    after=[s[z]['acc'+k] for z in ('left','right')]
    row('精修前 Acc@0.'+k,*before)
    row('精修后 Acc@0.'+k,*after)
    row('精修净增益，百分点',*[a-b for a,b in zip(after,before)])
lines+=['','三库指标等权平均。小目标按真框占图像面积小于 10% 定义，合并 6,938 条描述计算。精修前先将初始框裁到真实图像范围。精修净增益为同一模型精修后分数减精修前分数。该分解不能单独确定因果。','',
        '本次逐条核对 24,554 条验证描述，按 2,566 个图像组配对重采样 5,000 次。区间仅反映当前验证样本的波动，不包含换种子训练的波动。','',
        '第 6 轮未保持领先，未通过原定的全部推进条件。只有第 2、6、10 轮进行验证，未用测试集选轮次。','',
        '[原始对比](compare_R_vs_reference.json) · [实验方案](../EXPERIMENT_PLAN.md) · [归档校验](exp97-R-final.tar.gz.sha256)']
(r/'RESULTS.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
print('\n'.join(lines))
