"""GT-assisted diagnostic on cleaned validation. Cannot be used as an inference rule.
Compare ranking by 96-P pooled mass, old margin, area, center distance, or uniform.
"""
from shared_errors import D,R,VAL,checked,box448,read,offset,raw_iou,overlap
from data95 import mask56
from collections import defaultdict
import numpy as np
from torch.nn import functional as F
import torch,json

METHODS=['mass','mean','area','nearest','uniform']
STRATA=['wrong96','wrong91','wrong91_correct96','same_wrong']
def vote(scores,matched):
    # Mean credit across exact ties.
    ties=scores==scores.amax(1,keepdim=True)
    return ((ties & matched[None]).sum(1).double()/ties.sum(1)).numpy()

def summarize(data,rng):
    # One RGB image is a cluster, including its descriptions in other splits.
    a=data.sum(0)
    n=int(a[0])
    groups=data[data[:,0]>0]
    assert n and len(groups)
    boot=[]
    for _ in range(50):
        count=rng.multinomial(len(groups),[1/len(groups)]*len(groups),size=100)
        sampled=count@groups
        boot.extend(100*(sampled[:,1]-sampled[:,2])/sampled[:,0])
    return dict(rows=n,images=len(groups),credit=dict(zip(METHODS,a[1:].tolist())),
                pct=dict(zip(METHODS,(100*a[1:]/n).tolist())),
                mass_minus_mean_pp=100*(a[1]-a[2])/n,
                ci95=np.quantile(boot,[.025,.975]).tolist())

def run():
    torch.set_num_threads(1)
    source=R/'20261218-full90/app'
    db=checked(source/'inputs/instances_nogoogle.json')
    idx=checked(source/'checks/indices.json')
    rgb=checked(source/'checks/rgb.json')
    groups={}
    raw=np.zeros((len(STRATA),2566,1+len(METHODS)))
    splits={}
    for k in VAL:
        y=read(R/'20261218-full91/completed'/('select_'+k+'.pt'))
        x=read(R/'20261221-exp98/result'/(k+'.pt'))
        c=y['cache']
        assert x['row'].tolist()==idx[k]==c['row'].tolist()
        rows=[db[k][j] for j in idx[k]]
        assert torch.equal(x['gt'],torch.stack([box448(t) for t in rows]))
        assert [t['image_id'] for t in rows]==x['id'].tolist()
        assert torch.equal(x['wh'],c['wh'])
        old=y['predictions']['edge84001'].clone()
        old[:,:2]+=offset(c['wh'],448)-offset(c['wh'],384)
        new=x['PPP']
        gt=x['gt']
        wrong91=overlap(old,gt)<.5
        wrong96=overlap(new,gt)<.5
        logits=x['zP'].float()
        span=(448*x['wh'].float()/x['wh'].amax(1,keepdim=True)).round()
        left=(448-span)//2
        grid=torch.arange(28)*16+8
        valid=(grid>=left[:,:,None])&(grid<(left+span)[:,:,None])
        keep=(valid[:,1,:,None]&valid[:,0,None,:]).flatten(1)
        weight=logits.masked_fill(~keep,-torch.inf).softmax(1)
        members=defaultdict(dict)
        for j,t in enumerate(rows):
            members[t['image_id'],t['category_id']].setdefault(tuple(t['bbox']),j)
        cache={}
        def region(j):
            if j not in cache:
                cache[j]=F.avg_pool2d(mask56(rows[j])[None,None],2).flatten()
            return cache[j]
        summary={s:0 for s in STRATA}
        summary.update(multiple=0,eligible_errors=0)
        for j,t in enumerate(rows):
            cluster=groups.setdefault(rgb[str(t['image_id'])],len(groups))
            by_box=members[t['image_id'],t['category_id']]
            rivals=[v for b,v in by_box.items() if raw_iou(b,t['bbox'])<.1]
            if len(rivals)<2:continue
            summary['multiple']+=1
            if not (wrong96[j] or wrong91[j]):continue
            # Use only pairs with valid exclusive mask support on both sides.
            pos=region(by_box[tuple(t['bbox'])])-torch.stack([region(v) for v in rivals])
            hi=pos.clamp_min(0)
            lo=(-pos).clamp_min(0)
            good=((hi*keep[j]).sum(1)>.05)&((lo*keep[j]).sum(1)>.05)
            if good.sum()<2:continue
            summary['eligible_errors']+=1
            hi,lo=hi[good],lo[good]
            boxes=gt[torch.tensor(rivals)[good]]
            h=(overlap(old[j],boxes)>=.5)&wrong91[j]
            v=(overlap(new[j],boxes)>=.5)&wrong96[j]
            if not (h.any() or v.any()):continue
            scores=torch.stack([((lo-hi)*weight[j]).sum(1),
                ((lo/lo.sum(1,True)-hi/hi.sum(1,True))*logits[j]).sum(1),
                lo.sum(1),-(boxes[:,:2]-gt[j,:2]).square().sum(1),torch.zeros(len(boxes))])
            assert torch.isfinite(scores).all()
            for i,matched in enumerate([v,h,h&~wrong96[j],v&h]):
                if not matched.any(): continue
                summary[STRATA[i]]+=1
                raw[i,cluster,0]+=1
                raw[i,cluster,1:]+=vote(scores,matched)
        splits[k]=summary
        print(k,summary,flush=True)
    assert len(groups)==2566 and sum(s['multiple'] for s in splits.values())==6646
    rng=np.random.default_rng(99004)
    result={s:summarize(a,rng) for s,a in zip(STRATA,raw)}
    assert all(result[s]['rows']==sum(d[s] for d in splits.values()) for s in STRATA)
    result.update(splits=splits,updates=0,eval_type='annotated validation rival attribution only')
    (D/'rival_selection.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    for s in STRATA:print(s,result[s])
if __name__=='__main__':
    run()
