"""Only after inference. Same-category disjoint A and B, actual pooling weights."""
from diagnosis_stats93 import *
from data93 import mask48
import torch.nn.functional as F
import numpy as np

def run(k,rows,d):
    gt=d['gt']
    pred=d['oldcoarse']
    ids=defaultdict(list)
    for i,r in enumerate(rows):
        ids[r['image_id'],r['category_id']].append(i)
    byobj={}
    def mask(i):
        r=rows[i]
        key=r['image_id'],tuple(r['bbox'])
        if key not in byobj:byobj[key]=mask48(r)
        return byobj[key]
    score=overlap(pred,gt)
    values=[]
    for i in (score<.5).nonzero().flatten().tolist():
        r=rows[i]
        candidates=ids[r['image_id'],r['category_id']]
        ix=torch.tensor(candidates)
        ious=overlap(pred[i],gt[ix])
        ious[overlap(gt[i],gt[ix])>=.1]=-1
        if ious.max()<.5:continue
        j=candidates[int(ious.argmax())]
        g=mask(i)-mask(j)
        area=F.avg_pool2d(torch.stack([g.relu(),(-g).relu()]),2).flatten(1)
        h=torch.stack([d[n][i] for n in ('heat0','heatL','heatF')])
        mass=(h.double()@area.double().T)
        values.append(mass)
    return torch.stack(values)

def calc(t):
    r={}
    shares=t[:,:,0]/t.sum(2).clamp_min(1e-15)
    for i,k in enumerate(('91bf16','LoRA','F')):
        z=shares[:,i]
        r[k]=dict(n=len(t),median=statistics.median(z.tolist()),dominates=int((z>.5).sum()),
             target_median=statistics.median(t[:,i,0].tolist()),rival_median=statistics.median(t[:,i,1].tolist()),
             near_zero=int((z<.05).sum()),cross_up=int(((shares[:,0]<=.5)&(z>.5)).sum()),
             cross_down=int(((shares[:,0]>.5)&(z<=.5)).sum()),rise_10=int((z-shares[:,0]>.10).sum()),
             drop_10=int((z-shares[:,0]<-.10).sum()))
    return r

if __name__=='__main__':
    a=Path('/root/exp92/assets')
    db=checked(a/'inputs/instances_nogoogle.json')
    ids=checked(a/'checks/indices.json')
    results={}
    parts=[]
    for k in VAL:
        p=root/('diagnosis_'+k+'.pt')
        for step in range(210):
            if p.exists():break
            if (root/'diagnose.exit').exists():raise RuntimeError('missing data')
            time.sleep(2)
        d=read_weights(p)
        assert d['row'].tolist()==ids[k]
        rows=[db[k][i] for i in ids[k]]
        parts.append(run(k,rows,d))
        results[k]=calc(parts[-1])
        print(k,results[k],flush=True)
    t=torch.cat(parts)
    assert len(t)==991
    results['all']=calc(t)
    save(root/'diagnosis_pairs.json',results)
    print(results['all'])
