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

from geometry95 import clip,xy
def compare(a,b,e,rgb,plan,dims):
    for i in range(1,e+1):
        assert read(a/f'train{i}.json')['schedule']==read(b/f'train{i}.json')['schedule']==plan['schedules'][i-1]
    left,l=scores(a,e)
    right,r=scores(b,e)
    registry={}
    cats=read(Path(__file__).with_name('valcat97.json'))
    agg=np.zeros((2566,3,7))
    count={}
    diag={}
    for j,k in enumerate(VAL):
        x,y=left[k],right[k]
        assert all(torch.equal(x[u],y[u]) for u in ('gt','id','row'))
        ix=[registry.setdefault(rgb[str(t)],len(registry)) for t in x['id'].tolist()]
        g=x['gt']
        wh=torch.tensor(dims[k],dtype=torch.double)
        small=g[:,2:].prod(1)*wh.amax(1).square()/wh.prod(1)<.10
        stages=[]
        from collections import defaultdict
        groups=defaultdict(list)
        for h,id_ in enumerate(x['id'].tolist()):groups[id_].append(h)
        parts=list(map(torch.tensor,groups.values()))
        lidx=torch.cat([v.repeat_interleave(len(v)) for v in parts])
        ridx=torch.cat([v.repeat(len(v)) for v in parts])
        cat=torch.tensor(cats[k])
        rival=(cat[lidx]==cat[ridx])&(overlap(g[lidx],g[ridx])<.1)
        wrong=[]
        for obj in [x,y]:
            c=obj['coarse']
            assert c.shape==g.shape==obj['box'].shape and torch.isfinite(c).all() and torch.isfinite(obj['box']).all()
            z=overlap(obj['box'],g)
            z0=overlap(clip(c,wh).float(),g)
            cap=.25*c[:,2:].repeat(1,2)
            excess=(xy(c)-xy(g)).abs()>cap
            same=torch.zeros_like(small)
            same[lidx[rival&(z[lidx]<.5)&(overlap(obj['box'][lidx],g[ridx])>=.5)]]=True
            wrong.append(same.int())
            stages.append(dict(wrong_same=int(same.sum()),coarse50=int((z0>=.5).sum()),coarse75=int((z0>=.75).sum()),
                               final75=int((z>=.75).sum()),small75=int(((z>=.75)&small).sum()),
                               mixed=int((excess.any(1)&~excess.all(1)).sum()),
                               all_within=int((~excess.any(1)).sum())))
        diag[k]=stages
        u,v=(overlap(obj['box'],g) for obj in (x,y))
        diff=y['hit']-x['hit']
        d75=v.ge(.75).int()-u.ge(.75).int()
        mat=torch.stack([diff,d75,v.double()-u.double(),torch.ones_like(diff),d75*small,small,wrong[1]-wrong[0]],1)
        np.add.at(agg[:,j,:],ix,mat.numpy())
        count[k]=dict(old=l['splits'][k]['acc50'],new=r['splits'][k]['acc50'],
                      delta=r['splits'][k]['acc50']-l['splits'][k]['acc50'],
                      fixed=int((diff>0).sum()),hurt=int((diff<0).sum()),
                      fixed75=int((d75>0).sum()),hurt75=int((d75<0).sum()))
    assert len(registry)==2566 and agg[:,:,5].sum()==6938
    def metrics(z):
        macro=(z[:,:,:3]/z[:,:,3:4]).mean(1)
        micro=z[:,:,4].sum(1)/z[:,:,5].sum(1)
        return 100*np.column_stack((macro,micro,(z[:,:,6]/z[:,:,3]).mean(1)))
    rng=np.random.default_rng(95001)
    draws=[metrics(agg[rng.integers(len(registry),size=(100,len(registry)))].sum(1)) for _ in range(50)]
    names=('acc50','acc75','miou','small75','wrong_same_rate')
    delta=dict(zip(names,metrics(agg.sum(0,keepdims=True))[0].tolist()))
    ci=dict(zip(names,np.percentile(np.concatenate(draws),[2.5,97.5],axis=0).T.tolist()))
    for m in names[:3]:
        assert abs(delta[m]-(r['macro'][m]-l['macro'][m]))<1e-7
    small75=[100*sum(v[i]['small75'] for v in diag.values())/6938 for i in (0,1)]
    return dict(epoch=e,baseline=a.name,candidate=b.name,left=l['macro'],right=r['macro'],splits=count,
                delta=delta,ci95=ci,small75=small75,diagnostics=diag)

def decide(s):
    z=s[10]
    d=z['delta']
    checks=dict(primary=d['acc50']>=.30,positive_ci=z['ci95']['acc50'][0]>0,
                strict=d['acc75']>=.50,small=d['small75']>=1.,
                consistent=s[6]['delta']['acc50']>0,
                splits=all(x['delta']>=-.20 for x in z['splits'].values()))
    return dict(checks=checks,advance=all(checks.values()))

if __name__=='__main__':
    import argparse
    if not __debug__:raise RuntimeError('assertions required')
    p=argparse.ArgumentParser()
    p.add_argument('arm',choices=['R','D','S','Q','U'])
    p.add_argument('--against',choices=['reference','D','S','U'],default='reference')
    args=p.parse_args()
    assert args.arm!=args.against
    a,b=Path(args.against),Path(args.arm)
    plan,rgb,dims=[read(Path(f)) for f in ['protocol96.json','images96.json','valwh97.json']]
    table={e:compare(a,b,e,rgb,plan,dims) for e in (2,6,10)}
    gate=decide(table) if args.arm=='R' and args.against=='reference' else None
    if args.arm=='Q' and args.against=='reference':
        z=table[10]
        checks=dict(primary=z['delta']['acc50']>=.30,ci=z['ci95']['acc50'][0]>0,
                    wrong=z['delta']['wrong_same_rate']<=-.20,strict=z['delta']['acc75']>=-.20,
                    consistent=table[6]['delta']['acc50']>0,
                    splits=all(v['delta']>=-.20 for v in z['splits'].values()))
        gate=dict(advance=all(checks.values()),checks=checks)
    out=Path(f'compare_{b.name}_vs_{a.name}.json')
    out.with_suffix('.tmp').write_text(json.dumps(dict(gate=gate,results=table),indent=2,allow_nan=False))
    out.with_suffix('.tmp').replace(out)
    print(out,gate,table[10]['delta'],table[10]['ci95'])
