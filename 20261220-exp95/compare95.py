"""Compare completed A/C checkpoints on CPU. Never restore training state."""
import json
from pathlib import Path
from statistics import mean
import numpy as np
import torch
from geometry95 import overlap
P=Path(__file__).resolve().parent
D=P/'evidence'
rgb=json.loads((P.parent/'20261218-full90/app/checks/rgb.json').read_bytes())
splits=('val_refcoco_unc','val_refcocoplus_unc','val_refcocog_umd')
metrics=('acc50','acc75','miou')
def load(arm,e):
    p=D/arm/f'val{e}.json'
    if not p.exists():return None
    x=json.loads(p.read_bytes())
    assert [x['splits'][k]['n'] for k in splits]==[9994,9899,4661]
    for m in metrics:
        assert abs(mean(x['splits'][k][m] for k in splits)-x['macro'][m])<1e-6
    return x

def paired(e,a,c):
    files=[D/arm/f'val{e}.pt' for arm in 'AC']
    if not all(f.exists() for f in files):return {}
    x,y=[torch.load(f,map_location='cpu',weights_only=True) for f in files]
    groups={}
    diff={}
    idx={}
    for k in splits:
        assert all(torch.equal(x[k][j],y[k][j]) for j in ('gt','row','id'))
        idx[k]=[groups.setdefault(rgb[str(i)],len(groups)) for i in x[k]['id'].tolist()]
        z=[]
        for pack,stats in [(x,a),(y,c)]:
            v=overlap(pack[k]['box'],pack[k]['gt'])
            hit=v>=.5
            assert abs(hit.double().mean().item()*100-stats['splits'][k]['acc50'])<1e-6
            z.append(hit.int().numpy())
        diff[k]=z[1]-z[0]
    n=len(groups)
    sums=np.zeros((n,3,2))
    for j,k in enumerate(splits):
        np.add.at(sums[:,j,0],idx[k],diff[k])
        np.add.at(sums[:,j,1],idx[k],1)
    rng=np.random.default_rng(95001)
    samples=[]
    for _ in range(50):
        b=sums[rng.integers(n,size=(100,n))].sum(1)
        samples.extend(100*(b[:,:,0]/b[:,:,1]).mean(1))
    all_d=np.concatenate(list(diff.values()))
    return dict(fixed=int((all_d>0).sum()),hurt=int((all_d<0).sum()),delta_ci95=np.percentile(samples,[2.5,97.5]).tolist())

def compare():
    result={}
    for e in [2,6,10]:
        a,c=[load(arm,e) for arm in 'AC']
        if not (a and c):
            print(e,'missing',[k for k,v in zip('AC',[a,c]) if not v])
            continue
        checks=[]
        for i in range(1,e+1):
            reports=[D/k/f'train{i}.json' for k in 'AC']
            if all(p.exists() for p in reports):
                assert len({json.loads(p.read_bytes())['schedule'] for p in reports})==1
                checks.append(i)
        item=dict(A=a['macro'],C=c['macro'],matched_schedules=checks,
                  delta={m:c['macro'][m]-a['macro'][m] for m in metrics},
                  splits={k:[v['splits'][k]['acc50'] for v in (a,c)] for k in splits},**paired(e,a,c))
        print(e,item)
        result[e]=item
    if result:(D/'comparison.json').write_text(json.dumps(result,indent=2))
if __name__=='__main__':compare()
