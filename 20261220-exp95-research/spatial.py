"""Single-pass diagnostics from 91 caches. No fitting, no threshold sweep."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
from pathlib import Path
import sys, json, torch
from statistics import mean
P=Path(__file__).resolve().parent
sys.path.insert(0,str(P.parent/'20261220-exp93/app93'))
from geometry93 import overlap
D=P.parent/'20261220-exp94/results'
R=P.parent/'20261218-full91/completed'
torch.set_num_threads(3)

def candidates(cache,idx,base):
    wh=cache['wh'][idx].double()
    span=(384*wh/wh.amax(1,keepdim=True)).round()
    start=((384-span)//2)/384
    end=start+span/384
    axis=(torch.arange(24)+.5)/24
    y,x=torch.meshgrid(axis,axis,indexing='ij')
    grid=torch.stack([x,y],-1).view(1,-1,2)
    valid=((grid>=start[:,None])&(grid<end[:,None])).all(2)
    logits=cache['scores'][idx].float()*cache['scale']+cache['bias']
    assert valid.all(1).shape==(len(idx),) and logits.shape==valid.shape and valid.any(1).all()
    pos=(logits>0)&valid
    ll=torch.maximum(grid.masked_fill(~pos[:,:,None],2).amin(1)-1/48,start)
    rr=torch.minimum(grid.masked_fill(~pos[:,:,None],-1).amax(1)+1/48,end)
    env=torch.where(pos.any(1,keepdim=True),torch.cat([(ll+rr)*.5,rr-ll],1).float(),base)
    peak=grid[0,logits.masked_fill(~valid,-torch.inf).argmax(1)]
    lo=torch.maximum(peak-base[:,2:]/2,start)
    hi=torch.minimum(peak+base[:,2:]/2,end)
    relocated=torch.cat([(lo+hi)*.5,hi-lo],1).float()
    return dict(envelope=env,peak=relocated),int((~pos.any(1)).sum())

def run(k):
    load=lambda p:torch.load(p,weights_only=True,map_location='cpu')
    d=load(D/('verified_'+k+'.pt'))
    r=load(R/('select_'+k+'.pt'))
    rev={j:i for i,j in enumerate(r['cache']['row'].tolist())}
    ix=torch.tensor([rev[j] for j in d['row'].tolist()])
    assert torch.equal(r['predictions']['edge84001'][ix],d['91'])
    proposals,empty=candidates(r['cache'],ix,d['91'])
    g=d['gt']
    z=overlap(torch.stack([d[v] for v in ('91','368','448')],1),g[:,None])
    base=z[:,0]>=.5
    best=z.max(1).values
    miss=best<.5
    n=lambda m:int(m.sum())
    rate=lambda m:100*m.double().mean().item()
    successes=[]
    stats=dict(empty=empty,n=len(g))
    for label,box in proposals.items():
        assert torch.isfinite(box).all() and (box[:,2:]>0).all()
        ok=overlap(box,g)>=.5
        successes.append(ok)
        stats[label]=dict(a50=rate(ok),fixed=n(ok&~base),hurt=n(~ok&base),new=n(ok&miss),
            new_low=n(ok&(best<.1)),new_near=n(ok&miss&(best>=.3)),oracle=rate(ok|~miss))
    hit=torch.stack(successes,1).any(1)
    stats.update(any_new=n(hit&miss),any_low=n(hit&(best<.1)),oracle=rate(hit|~miss))
    return stats

out={k:run(k) for k in ['val_refcoco_unc','val_refcocoplus_unc','val_refcocog_umd']}
print(out)
print('macro',mean(v['oracle'] for v in out.values()))
(P/'spatial.json').write_text(json.dumps(out,indent=2),encoding='utf-8')
