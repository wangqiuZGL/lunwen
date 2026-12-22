"""Paired, RGB-clustered analysis. No test splits or GPU."""
from pathlib import Path
import sys, json, hashlib
import torch
import numpy as np
from geometry95 import overlap
from data95 import VAL
from statistics import mean
torch.set_num_threads(1)
read=lambda p:json.loads(p.read_bytes())
def scores(folder,e):
    pack=torch.load(folder/f'val{e}.pt',map_location='cpu',weights_only=True)
    meta=read(folder/f'val{e}.json')
    assert set(pack)==set(VAL) and set(meta['splits'])==set(VAL)
    for k,n in zip(VAL,(9994,9899,4661)):
        x=pack[k]
        assert meta['splits'][k]['n']==n==len(x['row'])==len(x['row'].unique())
        z=overlap(x['box'],x['gt'])
        x['hit']=z.ge(.5).int()
        for key,obs in zip(('acc50','acc75','miou'),(z>=.5,z>=.75,z)):
            assert abs(100*float(obs.double().mean())-meta['splits'][k][key])<1e-6
    for key in ('acc50','acc75','miou'):
        assert abs(mean(meta['splits'][k][key] for k in VAL)-meta['macro'][key])<1e-6
    return pack,meta

def compare(a,b,e,rgb,plan):
    for i in range(1,e+1):
        assert read(a/f'train{i}.json')['schedule']==read(b/f'train{i}.json')['schedule']==plan['schedules'][i-1]
    left,l=scores(a,e)
    right,r=scores(b,e)
    registry={}
    agg=np.zeros((2566,3,2))
    count={}
    for j,k in enumerate(VAL):
        x,y=left[k],right[k]
        assert all(torch.equal(x[u],y[u]) for u in ('gt','id','row'))
        ix=[registry.setdefault(rgb[str(t)],len(registry)) for t in x['id'].tolist()]
        diff=y['hit']-x['hit']
        np.add.at(agg[:,j,0],ix,diff.numpy())
        np.add.at(agg[:,j,1],ix,1.)
        count[k]=dict(old=l['splits'][k]['acc50'],new=r['splits'][k]['acc50'],
                      delta=r['splits'][k]['acc50']-l['splits'][k]['acc50'],
                      fixed=int((diff>0).sum()),hurt=int((diff<0).sum()))
    assert len(registry)==2566
    rng=np.random.default_rng(95001)
    draws=[]
    for _ in range(50):
        z=agg[rng.integers(len(registry),size=(100,len(registry)))].sum(1)
        draws.extend(100*(z[:,:,0]/z[:,:,1]).mean(1))
    return dict(epoch=e,baseline=a.name,candidate=b.name,left=l['macro'],right=r['macro'],splits=count,
                delta={m:r['macro'][m]-l['macro'][m] for m in ('acc50','acc75','miou')},
                ci95=np.percentile(draws,[2.5,97.5]).tolist())

def decide(s):
    # Only test advancement at the final scheduled endpoint.
    final=s[10]
    return bool(final['delta']['acc50']>=.5 and final['ci95'][0]>0
                and final['delta']['acc75']>=-.2 and s[6]['delta']['acc50']>0
                and all(x['delta']>=-.2 for x in final['splits'].values())
                and all(final['splits'][k]['delta']>=0 for k in VAL[1:]))

if __name__=='__main__':
    plan=read(Path('protocol96.json'))
    rgb=read(Path('images96.json'))
    a=Path('/root/exp95/C')
    b=Path('P')
    table={e:compare(a,b,e,rgb,plan) for e in (2,6,10)}
    decision={'P_advances':decide(table),'results':table}
    path=Path('comparison96.tmp')
    path.write_text(json.dumps(decision,indent=2))
    path.replace('comparison96.json')
    print('P advances',decision['P_advances'],'delta',table[10]['delta'],'CI',table[10]['ci95'])
