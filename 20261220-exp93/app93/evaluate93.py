"""Independent single-query predictions first. Group annotations enter only post hoc."""
from collections import defaultdict
from itertools import combinations
from math import comb
import torch
import numpy as np
from frozen91 import require,read_weights,sha
from data93 import VAL,raw_iou,box384
from geometry93 import overlap

REF=dict(zip(VAL,[
    '8cbd8dadd21b36a4851c487a779ff6238b7f11d936d1557ec29f13b90ce41602',
    '89aa672e4770c70b0a8c8089b651b7dbdfa62d39fddd6f66c8961a0300bcceaf',
    '8bc5d68969e4728bcaf8400b3b1b4df8125442821ca5673f3c59ca44d0d02141']))


def reference(a,c,k):
    path=a.base/('select_'+k+'.pt')
    require(sha(path)==REF[k],'wrong reference')
    d=read_weights(path)
    cache=d['cache']
    require(cache['row'].tolist()==c.idx[k],'reference order')
    gt=torch.stack([box384(r) for r in c.val[k]])
    torch.testing.assert_close(cache['target'],gt,atol=1e-6,rtol=0)
    return dict(gt=gt,row=cache['row'],box=d['predictions']['edge84001'],coarse=cache['pred'])


def wrong(pred,gt,by_id,categories=None):
    g=[torch.tensor(v) for v in by_id.values()]
    a=torch.cat([v.repeat_interleave(len(v)) for v in g])
    b=torch.cat([v.repeat(len(v)) for v in g])
    conflict=(overlap(pred[a],gt[b])>=.5)&(overlap(gt[a],gt[b])<.1)
    if categories is not None:
        conflict &= categories[a]==categories[b]
    flag=torch.zeros(len(gt),dtype=torch.bool)
    flag[a[conflict]]=True
    return flag & (overlap(pred,gt)<.5)


def grouped(rows,by_id,ok):
    all_ok=total=hits4=n4=0
    for indices in by_id.values():
        obj=defaultdict(dict)
        meaning=defaultdict(set)
        for i in indices:
            r=rows[i]
            s=' '.join(r['expressions'][0].lower().split())
            k=(r['category_id'],tuple(r['bbox']))
            obj[k].setdefault(s,i)
            meaning[s].add(k)
        counts={}
        for k,items in obj.items():
            ids=[i for s,i in items.items() if s and len(meaning[s])==1]
            if len(ids)<2:
                continue
            n=int(ok[ids].sum())
            total+=1
            all_ok+=int(n==len(ids))
            counts[k]=(comb(n,2),comb(len(ids),2))
        for x,y in combinations(counts,2):
            if x[0]==y[0] and raw_iou(x[1],y[1])<.1:
                hits4+=counts[x][0]*counts[y][0]
                n4+=counts[x][1]*counts[y][1]
    return dict(all_descriptions=[all_ok,total],four_correct=[hits4,n4])


def scores(c,k,ref,pred):
    rows=c.val[k]
    require(torch.equal(pred['row'],ref['row']) and torch.equal(pred['gt'],ref['gt']),'prediction keys')
    by_id=defaultdict(list)
    for i,r in enumerate(rows):
        by_id[r['image_id']].append(i)
    gt=ref['gt']
    for key in ('coarse','box'):
        t=pred[key]
        require(t.shape==gt.shape and torch.isfinite(t).all(),'bad predictions')
    z=overlap(pred['box'],gt)
    old=overlap(ref['box'],gt)
    coarse=overlap(ref['coarse'],gt)
    good,was=z>=.5,old>=.5
    fixed,broken=good&~was,~good&was
    other=wrong(ref['coarse'],gt,by_id)
    before=wrong(ref['box'],gt,by_id)
    after=wrong(pred['box'],gt,by_id)
    cat=torch.tensor([r['category_id'] for r in rows])
    same=wrong(ref['coarse'],gt,by_id,cat)
    was_same=wrong(ref['box'],gt,by_id,cat)
    is_same=wrong(pred['box'],gt,by_id,cat)
    border=~other&(coarse>=.4)&(coarse<.5)
    small=torch.tensor([r['bbox'][2]*r['bbox'][3]<.1*r['width']*r['height'] for r in rows])
    pct=lambda x:100*float(x.double().mean())
    d=dict(n=len(z),acc50=pct(good),acc75=pct(z>=.75),miou=pct(z),old50=pct(was),
           coarse50=pct(overlap(pred['coarse'],gt)>=.5),fixed=int(fixed.sum()),broken=int(broken.sum()),
           new_wrong=int((after&~before).sum()),wrong_repaired=int((before&good).sum()))
    d.update(grouped(rows,by_id,good))
    d.update(same_new=int((is_same&~was_same).sum()),same_repaired=int((was_same&good).sum()))
    d['strata']={key:[int(m.sum()),int((fixed&m).sum()),int((broken&m).sum())]
                 for key,m in dict(wrong=other,border=border,rest=~(other|border),small=small,
                                   far=~other&(coarse<.3),same=same).items()}
    return d


def summary(c,refs,pred):
    splits={k:scores(c,k,refs[k],pred[k]) for k in VAL}
    macro={m:sum(d[m] for d in splits.values())/3
           for m in ('acc50','acc75','miou','old50','coarse50')}
    macro['gain']=macro['acc50']-macro['old50']
    return dict(splits=splits,macro=macro)


def interval(c,new,old,repeats=10000):
    # One resampling unit per decoded RGB, shared across all three datasets.
    groups={}
    for k in VAL:
        a,b=new[k],old[k]
        require(a['row'].tolist()==c.idx[k]==b['row'].tolist() and
                torch.equal(a['gt'],b['gt']),'unaligned comparison')
        for r in c.val[k]:
            groups.setdefault(c.rgb[r['image_id']],len(groups))
    size=len(groups)
    agg=np.zeros((size,3,2),np.float64)
    for j,k in enumerate(VAL):
        def hits(d):
            return (overlap(d[k]['box'],d[k]['gt'])>=.5).double().numpy()
        ix=[groups[c.rgb[r['image_id']]] for r in c.val[k]]
        np.add.at(agg[:,j,0],ix,hits(new)-hits(old))
        np.add.at(agg[:,j,1],ix,1)
    rng=np.random.default_rng(93000)
    dist=[]
    for start in range(0,repeats,100):
        idx=rng.integers(size,size=(min(100,repeats-start),size))
        d=agg[idx].sum(1)
        require((d[:,:,1]>0).all(),'empty resampled split')
        dist.extend(100*(d[:,:,0]/d[:,:,1]).mean(1))
    d=agg.sum(0)
    return dict(gain=float(100*(d[:,0]/d[:,1]).mean()),rgb_groups=size,
                ci95=np.percentile(dist,[2.5,97.5]).tolist(),repeats=repeats)
