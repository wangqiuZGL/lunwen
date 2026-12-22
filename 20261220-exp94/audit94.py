"""CPU recheck with saved predictions, no images or GPU. Split membership saved in result order."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
from measure94 import VAL,consensus,read_weights,interval,wrong,overlap,splitid
from infer94 import choose
import torch
from pathlib import Path
import json
from collections import defaultdict
from statistics import mean
P=Path(__file__).resolve().parent
D=P/'results'
torch.set_num_threads(3)
meta=json.loads((D/'verified94.json').read_bytes())
screen=json.loads((D/'evidence0.json').read_bytes())
rep=json.loads((D/'evidence1.json').read_bytes())
assets=P.parent/'20261218-full90/app/checks'
rgb=json.loads((assets/'rgb.json').read_bytes()) if (assets/'rgb.json').exists() else None
idx=json.loads((assets/'indices.json').read_bytes()) if rgb else None
splits={}
rows={}
for k in VAL:
    x=read_weights(D/('verified_'+k+'.pt'))
    if idx is not None:
        assert sorted(x['row'].tolist())==sorted(idx[k])
    n=json.loads((D/'measure0_head.json').read_bytes())['splits'][k]['91']['n']
    parts=torch.arange(len(x['gt']))>=n
    if rgb:
        assert parts.tolist()==[bool(splitid(rgb[str(i)])) for i in x['id'].tolist()]
    splits[k]=parts
    candidates=torch.stack([x[a] for a in ('91','368','448')],1)
    x['majority']=consensus(candidates)
    x['mean3']=candidates.mean(1)
    assert torch.equal(x['91'],x['direct'])
    for key in ('strong','confidence'):
        assert ((x[key][:,None]==candidates).all(2).any(1)).all()
    rows[k]=x

def audit(part):
    registry={}
    ix={}
    bits=defaultdict(dict)
    summaries={}
    for k in VAL:
        mask=splits[k]==part if part<2 else torch.ones_like(splits[k])
        x={key:t[mask] for key,t in rows[k].items()}
        keys=[rgb[str(i)] if rgb else str(i) for i in x['id'].tolist()]
        ix[k]=[registry.setdefault(g,len(registry)) for g in keys]
        byid=defaultdict(list)
        for i,ident in enumerate(x['id'].tolist()):
            byid[ident].append(i)
        gt=x['gt']
        before=wrong(x['91'],gt,byid)
        summaries[k]={}
        for key in ('direct','confidence','strong','majority','mean3','368','448'):
            box=x[key]
            # Independent direct xyxy implementation.
            def corners(z):
                return (z[:,:2]-.5*z[:,2:]).clamp(0,1),(z[:,:2]+.5*z[:,2:]).clamp(0,1)
            a,b=corners(box)
            c,d=corners(gt)
            inter=(torch.minimum(b,d)-torch.maximum(a,c)).clamp_min(0).prod(1)
            z=inter/((b-a).prod(1)+(d-c).prod(1)-inter).clamp_min(1e-9)
            ok=z>=.5
            bits[key][k]=ok.int()
            summaries[k][key]=dict(a50=100*float(ok.double().mean()),a75=100*float((z>=.75).double().mean()),
                                   miou=100*float(z.double().mean()),wrong_n=int(wrong(box,gt,byid).sum()),
                                   resolved_from_wrong=int((ok&before).sum()))
            if key in ('direct','confidence','strong'):
                if part==2:ref=meta['splits'][k][key]
                else:ref=(rep if part else screen)[key]['splits'][k]
                for name in ('a50','a75','miou'):
                    assert abs(summaries[k][key][name]-ref[name])<1e-6
    comparisons={}
    for left,right in [('confidence','direct'),('strong','direct'),('strong','confidence'),
                       ('confidence','majority'),('confidence','mean3')]:
        delta={k:bits[left][k]-bits[right][k] for k in VAL}
        comparisons[left+'-'+right]=dict(delta=100*mean(float(t.double().mean()) for t in delta.values()),
              interval=interval(delta,ix,len(registry),10000))
    return dict(grouping='rgb' if rgb else 'id',images=len(registry),comparisons=comparisons,splits=summaries)
result={name:audit(i) for name,i in [('confirmation',1),('all',2)]}
result['screen_images']=len({int(i) for k in VAL for i in rows[k]['id'][~splits[k]]})
# The deployment selector must use the concentration and disagreement veto as recorded.
a=torch.tensor([.3,.3,.1,.1])
b=torch.tensor([.8,.8,.1,.1])
boxes=torch.stack([torch.stack([a,b,a]),torch.stack([a,a+.001,b])])
s=torch.zeros(2,3,576)
s[:,1,0]=10
for key in ('confidence','strong'):
    v,i,c=choose(boxes,s,torch.tensor(1.),torch.tensor(0.),key)
    assert torch.isfinite(v).all() and (v[0]==b).all()
    if key=='confidence':assert i.tolist()==[1,0]
print(result['confirmation']['comparisons'])
print(result['all']['comparisons'])
print({k:sum(z[k]['wrong_n'] for z in result['all']['splits'].values()) for k in ('direct','confidence','strong')})
(D/'audit94.json').write_text(json.dumps(result,indent=2))
