"""Factorial decomposition of validation-only outputs. No model selection or update."""
from pathlib import Path
import os,sys,itertools,json,numpy as np
os.environ['CUDA_VISIBLE_DEVICES']=''
D=Path(__file__).resolve().parent
sys.path.insert(0,str(Path.cwd()))
import torch
from geometry95 import clip,overlap
from data95 import VAL
from collections import defaultdict
torch.set_num_threads(1)
read=lambda p:json.loads(Path(p).read_bytes())
rgb=read('images96.json')
cat=read('valcat97.json')
keys=[''.join(x) for x in itertools.product('PR',repeat=3)]
groups=['all','rival','other','rival_small','rival_large']
metrics=['acc50','acc75','miou','net50','fix50','hurt50','wrong_same','net75']
registry={}
full=np.zeros((2566,3,len(groups),1+len(keys)*len(metrics)))
summary=read(D/'summary98.json')
splits={}
for j,k in enumerate(VAL):
    obj=torch.load(D/(k+'.pt'),map_location='cpu',weights_only=True)
    assert obj['row'].unique().numel()==len(obj['row'])==[9994,9899,4661][j]
    g,wh=obj['gt'],obj['wh'].double()
    idx=[registry.setdefault(rgb[str(i)],len(registry)) for i in obj['id'].tolist()]
    same=defaultdict(list)
    for i,im in enumerate(obj['id'].tolist()):same[im,cat[k][i]].append(i)
    values=list(map(torch.tensor,same.values()))
    l=torch.cat([v.repeat_interleave(len(v)) for v in values])
    r=torch.cat([v.repeat(len(v)) for v in values])
    ok=overlap(g[l],g[r])<.1
    l,r=l[ok],r[ok]
    rival=torch.zeros(len(g),dtype=torch.bool)
    rival[l]=True
    small=g[:,2:].prod(1)*wh.amax(1).square()/wh.prod(1)<.10
    masks=[rival|~rival,rival,~rival,rival&small,rival&~small]
    coarse={n:overlap(clip(obj['c'+n],wh).float(),g) for n in 'PR'}
    cols=[torch.ones(len(g),dtype=torch.double)]
    splits[k]={}
    for name in keys:
        before=coarse[name[0]]
        z=overlap(obj[name],g)
        wrong=torch.zeros_like(rival)
        wrong[l[(z[l]<.5)&(overlap(obj[name][l],g[r])>=.5)]]=True
        hit=z.ge(.5).int()
        init=before.ge(.5).int()
        row=[hit,z.ge(.75),z,hit-init,hit*(1-init),(1-hit)*init,wrong,z.ge(.75).int()-before.ge(.75).int()]
        splits[k][name]={a:float(b.double().mean()*100) for a,b in zip(metrics,row)}
        np.testing.assert_allclose(summary[k][name],[splits[k][name][tt] for tt in metrics[:3]],atol=1e-7)
        cols.extend(row)
    mat=torch.stack(cols,1).double().numpy()
    for h,m in enumerate(masks):
        np.add.at(full[:,j,h,:],idx,mat*m.double().numpy()[:,None])
assert len(registry)==2566
# Average each switch across the six paths from PPP to RRR, keeping the full interaction structure.
diffs={}
for a in keys:
    for i,c in enumerate(a):
        if c!='P':continue
        b=a[:i]+'R'+a[i+1:]
        u=np.zeros(8)
        u[keys.index(b)]=1
        u[keys.index(a)]=-1
        diffs[b+'-'+a]=u
for i,n in enumerate(('box','map','head')):
    v=np.zeros(8)
    for order in itertools.permutations(range(3)):
        old='PPP'
        for t in order:
            new=old[:t]+'R'+old[t+1:]
            if t==i:v+=diffs[new+'-'+old]/6
            old=new
    diffs[n]=v
diffs['total']=np.eye(8)[7]-np.eye(8)[0]
np.testing.assert_allclose(sum(diffs[n] for n in ('box','map','head')),diffs['total'],atol=1e-10)
A=np.array(list(diffs.values()))
def score(b):
    den=b[...,:1]
    assert (den>0).all()
    return (b[...,1:]/den).mean(1).reshape(len(b),len(groups),8,len(metrics))*100
def changes(s):return np.einsum('ij,nkjm->nkim',A,s,optimize=True)
vals=score(full.sum(0,keepdims=True))
delta=changes(vals)[0]
assert abs(vals[0,0,0,0]-81.23459070136)<1e-6
assert abs(vals[0,0,7,0]-80.98082191533)<1e-6
rng=np.random.default_rng(95001)
# Resample just the additive contrasts in the three prespecified main cohorts.
sel=[metrics.index(m) for m in ['acc50','acc75','net50','miou']]
den=full[:,:,:3,:1]
num=full[:,:,:3,1:].reshape(2566,3,3,8,len(metrics))[...,sel]
stack=np.concatenate([den,num.reshape(2566,3,3,-1)],-1)
draws=[]
for i in range(50):
    ids=rng.integers(2566,size=(100,2566))
    freq=np.stack([np.bincount(x,minlength=2566) for x in ids]).astype(float)
    s=(freq@stack.reshape(2566,-1)).reshape(100,*stack.shape[1:])
    vals0=(s[...,1:]/s[...,:1]).mean(1).reshape(100,3,8,len(sel))*100
    draws.append(changes(vals0))
ci=np.percentile(np.concatenate(draws),[2.5,97.5],axis=0)
out=dict(splits=splits)
for h,n in enumerate(groups):
    x=dict(n=int(full[:,:,h,0].sum()),macro={},effects={})
    for j,k in enumerate(keys):
        x['macro'][k]=dict(zip(metrics,vals[0,h,j].tolist()))
    for i,k in enumerate(diffs):
        x['effects'][k]={m:[float(delta[h,i,q])]+(ci[:,h,i,sel.index(q)].tolist() if h<3 and q in sel else []) for q,m in enumerate(metrics)}
    out[n]=x
    print(n,x['n'],{k:round(x['macro'][k]['acc50'],3) for k in keys},flush=True)
    print({k:np.round(x['effects'][k]['net50'],3).tolist() for k in ('box','map','head','total')},flush=True)
assert out['rival']['n']==18015 and out['rival_small']['n']==5700
assert abs(out['all']['effects']['total']['net50'][0]+.43034775)<1e-5
(D/'effects98.json').write_text(json.dumps(out,indent=2,allow_nan=False))
