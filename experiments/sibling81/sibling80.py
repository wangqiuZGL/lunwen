"""Training-only, matched-view comparison of expressions for one annotated object."""
import random
from collections import defaultdict
import numpy as np
import torch
from instance_competition79 import InstanceDataset79,Collate79,training_loss79

def order80(index,seed):
    # Pack complete groups into 16 slots, keeping each row exactly once.
    rng=random.Random(seed)
    groups=defaultdict(list)
    for row in index['rows']: groups[row['object_index']].append(row['position'])
    buckets=defaultdict(list)
    for ids in groups.values():
        rng.shuffle(ids)
        for k in range(0,len(ids),16):
            block=ids[k:k+16]
            buckets[len(block)].append(block)
    for blocks in buckets.values():rng.shuffle(blocks)
    order=[]
    while buckets:
        space=16-len(order)%16
        fits=[n for n in buckets if n<=space]
        n=rng.choices(fits,weights=[len(buckets[t]) for t in fits])[0] if fits else min(buckets)
        block=buckets[n].pop()
        if not buckets[n]:del buckets[n]
        order.extend(block)
    assert sorted(order)==list(range(len(index['rows'])))
    return order

class Matched80(InstanceDataset79):
    epoch=0
    cached=None
    def candidates(self,i):
        target=self.row_object[i]
        return [target]+[j for j in self.byimage[self.index['objects'][target]['image']] if j!=target]

    def __getitem__(self,i):
        target=self.row_object[i]
        key=(self.epoch,target)
        if self.cached is None or self.cached[0]!=key:
            seed=80001+self.epoch*100000+target
            random.seed(seed);np.random.seed(seed);torch.random.default_generator.manual_seed(seed)
            item,meta=super().__getitem__(i)
            if item[6]!=self.native.images[i][3].lower():raise ValueError('Unexpected text augmentation')
            self.cached=(key,item,meta,self.candidates(i))
        _,item,meta,ids=self.cached
        # Native collate consumes the raw phrase, not the unused BERT token fields.
        # All visual fields including the transformed masks come from ONE draw.
        text=self.native.images[i][3].lower()
        item=(*item[:6],text,*item[7:])
        keep=[ids.index(j) for j in super().candidates(i)]
        side=dict(meta,phrase80=' '.join(text.split()),source_index=self.index['rows'][i]['source_index'],
                  ann_ids=[meta['ann_ids'][j] for j in keep],box=meta['box'][keep],polygon=meta['polygon'][keep])
        return item,side

class Batch80(Collate79):
    def __call__(self,items):
        first={}
        for x,m in items:
            y=first.setdefault(m['ann_ids'][0],x)
            if not torch.equal(x[0],y[0]) or not np.array_equal(x[4],y[4]) or not np.array_equal(x[1],y[1]):
                raise ValueError('Inconsistent sibling geometry')
        return super().__call__(items)

def quality(pred,gt):
    def corners(b):return b[:,:2]-b[:,2:]/2,b[:,:2]+b[:,2:]/2
    l,r=corners(pred.detach().float());l=l.clamp(0,1);r=r.clamp(0,1)
    a,b=corners(gt.float())
    inter=(torch.minimum(r,b)-torch.maximum(l,a)).clamp_min(0).prod(1)
    return inter/((r-l).prod(1)+(b-a).prod(1)-inter).clamp_min(1e-8)

def transfer80(scores,pred,gt,side,mode='guided'):
    if mode not in ('guided','fixed','symmetric'):raise ValueError(mode)
    if scores.shape!=(len(side),576):raise ValueError('Expect B x 576')
    q=quality(pred,gt)
    if not torch.isfinite(q).all() or not torch.isfinite(scores).all():raise FloatingPointError()
    gaps=[];groups=defaultdict(list)
    for i,m in enumerate(side):
        groups[m['ann_ids'][0]].append(i)
        c=m['polygon'].float();b=m['box'].float()
        u=(c[:1]-c[1:]).relu();v=(c[1:]-c[:1]).relu()
        keep=(u.sum(1)>=1)&(v.sum(1)>=1)&((b[:1]-b[1:]).relu().sum(1)>=1)&((b[1:]-b[:1]).relu().sum(1)>=1)
        w=u/u.sum(1,True).clamp_min(1)-v/v.sum(1,True).clamp_min(1)
        g=w.to(scores.device)@scores[i].float()
        gaps.append({m['ann_ids'][j+1]:g[j] for j in keep.nonzero().flatten().tolist()})
    losses=[];pairs=0;eligible=0;teachers=0;inversions=0
    for ids in groups.values():
        for i in ids:
            terms=[];has=False;reliable=False;inverted=False
            for obj,g in gaps[i].items():
                js=[j for j in ids if side[j]['phrase80']!=side[i]['phrase80'] and obj in gaps[j]]
                if not js:continue
                has=True
                ref=torch.stack([gaps[j][obj].detach() for j in js])
                if mode=='symmetric':
                    terms.append((g-ref.mean()).abs());continue
                best=ref.masked_fill(q[js]<.5,-torch.inf).max()
                if best<.05:continue
                reliable=True
                if g.detach()>=.05:continue
                if g.detach()<=0:inverted=True
                target=best.clamp(max=.2) if mode=='guided' else g.new_tensor(.05)
                # Huber smoothing keeps the gradient dependent on teacher margin.
                terms.append(torch.nn.functional.smooth_l1_loss(g,target,beta=.2))
            eligible+=int(has);teachers+=int(reliable);inversions+=int(inverted)
            if terms:losses.append(torch.stack(terms).mean());pairs+=len(terms)
    loss=torch.stack(losses).mean() if losses else scores.float().sum()*0
    return loss,dict(queries=len(side),eligible=eligible,reliable=teachers,active=len(losses),
                     active_pairs=pairs,inverted=inversions)

def train80(args,outputs,gt,mask,side,interface,native_loss,*,mode,weight=.1):
    parts,stats=training_loss79(args,outputs,gt,mask,side,interface,native_loss,
        weight=weight if mode=='polygon' else 0.)
    if mode!='base' and mode!='polygon' and weight:
        extra,stats=transfer80(outputs[2],outputs[0],gt,side,mode)
        parts['loss_sibling80']=weight*extra
    return parts,stats
