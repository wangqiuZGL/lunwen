"""Validation-only complementarity audit. No parameter updates or threshold search."""
from pathlib import Path
import json
import torch
import numpy as np
from itertools import combinations
D=Path(__file__).resolve().parent
r=D.parent
torch.set_num_threads(2)
load=lambda f:torch.load(f,map_location="cpu",weights_only=True)
read=lambda f:json.loads(f.read_bytes())
def iou(a,b):
    def corners(x):
        return x[:,:2]-x[:,2:]/2,x[:,:2]+x[:,2:]/2
    p,q=corners(a)
    h,k=corners(b)
    inter=(torch.minimum(q,k)-torch.maximum(p,h)).clamp_min(0).prod(-1)
    return inter/((q-p).prod(-1)+(k-h).prod(-1)-inter).clamp_min(1.e-9)
def pad(wh,n):
    w=wh.double()
    return (((n-(n*w/w.amax(1,keepdim=True)).round())//2)/n).float()
def gate(old, c, p, early, alt):
    # Purely geometric agreement, no labels or confidence fitting.
    agree=torch.stack([iou(a,b)>=.5 for a,b in combinations([c,p,early,alt],2)]).all(0)
    return (iou(old,p)<.1)&agree
root91=r/'20261218-full91/completed'
dirs={'A':r/'20261220-exp95/evidence/A','C':r/'20261220-exp95/evidence/C',
      'P':r/'20261221-exp96/result/P','R':r/'20261221-exp97/result/R',
      'P6':r/'20261221-exp96/result/P'}
packs={m:load(d/('val6.pt' if m=='P6' else 'val10.pt')) for m,d in dirs.items()}
rgb=read(r/'20261218-full90/app/checks/rgb.json')
sources=read(r/'20261218-full90/app/inputs/instances_nogoogle.json')
groups={}
splits={}
boot=np.zeros((2566,3,3))
for j,(k,n) in enumerate(zip(['val_refcoco_unc','val_refcocoplus_unc','val_refcocog_umd'],[9994,9899,4661])):
    y=load(root91/('select_'+k+'.pt'))
    a=y['cache']
    x=packs['P'][k]
    assert len(x['id'])==n==x['row'].unique().numel()
    assert torch.equal(x['row'],a['row'])
    assert all(sources[k][i]['image_id']==im for i,im in zip(x['row'].tolist(),x['id'].tolist()))
    p={m:pack[k]['box'] for m,pack in packs.items()}
    for m,pack in packs.items():
        assert all(torch.equal(pack[k][field],x[field]) for field in ('gt','row','id'))
    offset=pad(a['wh'],448)-pad(a['wh'],384)
    mapped=a['target'].clone()
    mapped[:,:2]+=offset
    assert (mapped-x['gt']).abs().max()<1.e-6
    base=y['predictions']['edge84001']
    old=base.clone()
    old[:,:2]+=offset
    flag=gate(old,p['C'],p['P'],p['P6'],p['R'])
    z={m:iou(v,x['gt']) for m,v in p.items()}
    z['91']=iou(base,a['target'])
    for m,d in dirs.items():
        check=read(d/('val6.json' if m=='P6' else 'val10.json'))['splits'][k]
        assert abs((z[m]>=.5).double().mean().item()*100-check['acc50'])<1.e-6
    h={m:v>=.5 for m,v in z.items()}
    good=h['91']
    rescue=~good & h['P']
    harm=good & ~h['P']
    rate=lambda v:100*v.double().mean().item()
    gains=rescue.int()-harm.int()
    changed=flag*gains
    oracle=good|h['P']
    bothmiss=~oracle
    splits[k]=dict(n=n,acc={m:rate(v) for m,v in h.items()},rescues=int(rescue.sum()),losses=int(harm.sum()),
        upper=rate(oracle),both_miss=int(bothmiss.sum()),both_below_01=int(((z['91']<.1)&(z['P']<.1)).sum()),
        rescue_also_A=int((rescue & h['A']).sum()),rescue_also_C=int((rescue & h['C']).sum()),
        rescue_stable=int((rescue & h['P6'] & h['R']).sum()),rescue_when_91_below_01=int((rescue & (z['91']<.1)).sum()),
        rescue_after_C_lost=int((rescue & ~h['C']).sum()),agreement_count=int(flag.sum()),
        fixed=int((flag&rescue).sum()),hurt=int((flag&harm).sum()),gate_delta=rate(changed),
        gate_strict_delta=rate(flag*((z['P']>=.75).int()-(z['91']>=.75).int())))
    ix=[groups.setdefault(rgb[str(i)],len(groups)) for i in x['id'].tolist()]
    for t,v in enumerate([changed,rescue,torch.ones(n)]):
        np.add.at(boot[:,j,t],ix,v.numpy())
assert len(groups)==2566
avg=lambda f:float(np.mean([f(v) for v in splits.values()]))
macro={m:avg(lambda v:v['acc'][m]) for m in z}
assert abs(macro['91']-87.1514)<.0001
macro.update({key:avg(lambda v:v[key]) for key in ('upper','gate_delta','gate_strict_delta')})
rng=np.random.default_rng(99001)
out=[]
for _ in range(50):
    freq=rng.multinomial(len(groups),[1/len(groups)]*len(groups),size=100)
    draws=(freq@boot.reshape(len(groups),-1)).reshape(100,3,3)
    out.append(100*(draws[:,:,:2]/draws[:,:,2:]).mean(1))
ci=np.quantile(np.vstack(out),[.025,.975],axis=0)
counts={t:sum(v[t] for v in splits.values()) for t in next(iter(splits.values())) if t not in ('acc','upper','gate_delta','gate_strict_delta')}
res=dict(macro=macro,counts=counts,gate_ci=ci[:,0].tolist(),oracle_gain_ci=ci[:,1].tolist(),splits=splits)
print(json.dumps({k:v for k,v in res.items() if k!='splits'},indent=2))
(D/'results.json').write_text(json.dumps(res,indent=2)+'\n',encoding='utf8')

