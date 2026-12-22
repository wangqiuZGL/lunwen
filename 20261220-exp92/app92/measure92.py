"""Coverage, outcome accounting and paired validation inference. All rates in percent."""
import collections
import numpy as np
import torch
from decision92 import budget
from proposal92 import overlap
from frozen91 import require

def groups(d):
    # Same-image same-split annotated rivals. Fixed by the 91 coarse frame.
    idx=collections.defaultdict(list)
    for j,i in enumerate(d['id'].tolist()):
        idx[i].append(j)
    parts=[torch.tensor(v) for v in idx.values()]
    a=torch.cat([v.repeat_interleave(len(v)) for v in parts])
    b=torch.cat([v.repeat(len(v)) for v in parts])
    g,p=d['gt'],d['coarse']
    z=overlap(p,g)
    other=torch.zeros(len(g),dtype=torch.bool)
    other[a[(z[a]<.5)&(overlap(p[a],g[b])>=.5)&(overlap(g[a],g[b])<.1)]]=True
    return {'wrong':other,'border':~other&(z<.5)&(z>=.3),'far':~other&(z<.3),'damaged':z>=.5}

def oracle(d):
    z=overlap(d['base'],d['gt'])
    avail=overlap(d['boxes'],d['gt'][:,None])>=.5
    order=d['score'].argsort(dim=1,descending=True)
    hits=avail.gather(1,order)
    pct=lambda x:float(x.double().mean()*100)
    g=groups(d)
    result=dict(n=len(z),base=pct(z>=.5),available=pct((z<.5)&hits.any(1)))
    for k in (1,3,8):
        result['recall'+str(k)]=pct(hits[:,:k].any(1))
    for name,m in g.items():
        m=m&(z<.5)
        result[name]=pct(hits[m].any(1)) if m.any() else 0.
        result[name+'_errors']=int(m.sum())
    p=overlap(d['boxes'][:,:,None],d['boxes'][:,None,:])
    ii,jj=torch.triu_indices(8,8,offset=1)
    result['duplicate']=pct(p[:,ii,jj]>=.8)
    result['pair_iou']=pct(p[:,ii,jj])
    return result

def summarize(d,index):
    b=overlap(d['base'],d['gt'])
    z=overlap(d['boxes'],d['gt'][:,None])
    a=torch.cat([b[:,None],z],1).gather(1,index[:,None]).squeeze(1)
    out=budget(b,z,index)
    pct=lambda x:float(x.double().mean()*100)
    require(abs(out['final']-pct(a>=.5))<1e-7,'outcome accounting')
    out.update(acc75=pct(a>=.75),base75=pct(b>=.75),miou=pct(a),
               fixed=int(((a>=.5)&(b<.5)).sum()),broken=int(((a<.5)&(b>=.5)).sum()))
    for name,m in groups(d).items():
        out['fix_'+name]=int((m&(a>=.5)&(b<.5)).sum())
    return out,(a>=.5).double()-(b>=.5).double()

def macro(table):
    return {m:sum(r[m] for r in table.values())/len(table) for m in next(iter(table.values()))
            if isinstance(next(iter(table.values()))[m],float)}

def paired_interval(rows):
    ids=np.unique(np.concatenate([i.numpy() for i,v in rows]))
    g=np.zeros((len(ids),len(rows),2))
    for j,(ii,v) in enumerate(rows):
        ix=np.searchsorted(ids,ii.numpy())
        g[:,j,0]=np.bincount(ix,minlength=len(ids))
        g[:,j,1]=np.bincount(ix,weights=v.numpy(),minlength=len(ids))
    rng=np.random.default_rng(92001)
    vals=[]
    for _ in range(100):
        x=g[rng.integers(0,len(g),(50,len(g)))].sum(1)
        vals.extend((100*x[:,:,1]/x[:,:,0].clip(min=1)).mean(1))
    return np.percentile(vals,[2.5,97.5]).tolist()
