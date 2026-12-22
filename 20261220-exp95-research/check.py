"""Independent check with experiment 91's original box metric. Validation only."""
import os,sys,json,torch
from pathlib import Path
from statistics import mean
os.environ['CUDA_VISIBLE_DEVICES']=''
P=Path(__file__).resolve().parent
R=P.parent/'20261218-full91'
sys.path.insert(0,str(R/'app'))
from readout82 import iou
torch.set_num_threads(2)
d=json.loads((P/'diagnosis.json').read_bytes())
s=json.loads((P/'spatial.json').read_bytes())
x=json.loads((P/'train_audit.json').read_bytes())
q=json.loads((P.parent/'20261220-exp92/coverage.json').read_bytes())
assert x['full']['object_pairs']['paired']==q['pairs']
res=[]
for k in ['val_refcoco_unc','val_refcocoplus_unc','val_refcocog_umd']:
    off=torch.load(R/'completed'/('official_'+k+'.pt'),weights_only=True,map_location='cpu')
    z=torch.load(P.parent/'20261220-exp94/results'/('verified_'+k+'.pt'),weights_only=True,map_location='cpu')
    t=off['cache']['target']
    gt=t[z['row']]
    assert z['row'].unique().numel()==len(gt)
    ok=[iou(z[j],gt)>=.5 for j in ['91','368','448']]
    miss=~(ok[0]|ok[1]|ok[2])
    n=int(miss.sum())
    assert d[k]['counts']['miss_all']==n
    assert abs(100*(len(t)-n)/len(t)-d[k]['official']['optimistic'])<1e-7
    gate=iou(z['confidence'],gt)>=.5
    assert not (gate&miss).any()
    assert s[k]['any_new']<=s[k]['envelope']['new']+s[k]['peak']['new']
    rate=lambda p:100*int((iou(p,t)>=.5).sum())/len(t)
    public=mean(rate(off['predictions']['edge'+str(seed)]) for seed in [84001,84002,84003])
    assert abs(public-d[k]['official']['base'])<.05
    res.append(public)
    print(k,'three-head score mean',public,'official n',len(t),'uncovered',len(t)-len(gt),'known missed',n)
print('val 3 average',mean(res),'upper',d['official_macro']['optimistic'])
