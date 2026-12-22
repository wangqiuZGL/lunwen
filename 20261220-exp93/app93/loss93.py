"""Per-example losses and whole-effective-batch teacher assignment."""
import torch
import torch.nn.functional as F
from frozen91 import require
from geometry93 import overlap

ARMS=('B','F','E','M','C','S','FIX','P','V')


def distance(b,t):
    return 5*(b-t).abs().sum(-1)+2*(1-overlap(b,t,giou=True))


def base_loss(o,x):
    valid=x['valid']
    target=(x['mask']/valid.clamp_min(1e-8)).clamp(0,1)
    z=o['logits']
    pred=z.sigmoid()
    pt=target*pred+(1-target)*(1-pred)
    ce=F.binary_cross_entropy_with_logits(z,target,reduction='none')
    focal=(valid*ce*(1-pt).square()*(.75-.5*target)).sum(1)/valid.sum(1).clamp_min(1)
    dice=1-(2*(valid*pred*target).sum(1)+1)/((valid*(pred+target)).sum(1)+1)
    return (distance(o['coarse'],x['gt'])+.5*distance(o['box'],x['gt'])+.5*(focal+dice)).mean()


@torch.no_grad()
def allocation(j):
    a,b,c,d=j.unbind(1)
    gp=((b-a)+(d-c))/2
    gv=((c-a)+(d-b))/2
    require(torch.isfinite(j).all() and torch.allclose(gp+gv,d-a,atol=1e-6),'invalid swaps')
    pos=torch.stack([gp,gv],1).clamp_min(0)
    return pos[:,0]/pos.sum(1).clamp_min(1e-9)


def exchanges(net,o,x):
    # Groups occupy an intact prefix of each effective batch.
    pair=x['paired']
    n=int(pair.sum())
    require(n%4==0 and pair[:n].all(),'group order')
    p,v=o['p'],o['v']
    ids=torch.arange(n,device=p.device).reshape(-1,2)
    gt=x['gt'][:n]
    require((gt[::2]==gt[1::2]).all() and (x['id'][:n].reshape(-1,4)==x['id'][:n:4,None]).all(),
            'misaligned pair')
    with torch.no_grad():
        iou=overlap(o['coarse'][:n],gt)
        require(torch.isfinite(o['coarse']).all() and torch.isfinite(iou).all(),'nonfinite before teacher selection')
        hi=iou[ids].argmax(1)
        t=ids[:,0]+hi
        q=ids[:,0]+1-hi
        ok=(iou[t]>=.60)&(iou[t]-iou[q]>=.10)
        t,q=t[ok],q[ok]
    target=gt[q]
    # b01 tests the learner's P, b10 tests the learner's V.
    b01=net.regressor(p[q],v[t].detach())
    b10=net.regressor(p[t].detach(),v[q])
    with torch.no_grad():
        j=torch.stack([iou[q],overlap(b10,target),overlap(b01,target),iou[t]],1)
    return dict(q=q,t=t,j=j,w=allocation(j),lp=distance(b01,target),lv=distance(b10,target))


def extra(net,arm,o,x,e,fixed=None):
    require(arm in ARMS,'arm')
    q,t,w=e['q'],e['t'],e['w']
    if arm=='B' or not len(q):
        return o['coarse'].new_zeros(())
    p,v=o['p'],o['v']
    if arm=='C':
        # Two statements for the other object in the same four-sentence group.
        other=(q//4)*4+(1-(q%4)//2)*2
        keys=torch.stack((t,other,other+1),1)
        vec=F.normalize((p[...,None]*v).sum(1),dim=1)
        sim=(vec[q,None]*vec[keys].detach()).sum(2)/.07
        return F.cross_entropy(sim,torch.zeros_like(q))
    if arm=='M':
        m=F.normalize(x['mask'][q],p=1,dim=1)
        lp=F.kl_div(o['logits'][q].log_softmax(1),m,reduction='batchmean')
        lv=distance(net.regressor(m,v[q]),x['gt'][q]).mean()
        return .5*(lp+lv)
    if arm=='E':
        w=.5
    elif arm=='S':
        w=w.roll(1)
    elif arm=='FIX':
        require(fixed is not None and 0<=fixed<=1,'missing train-scan mean')
        w=fixed
    elif arm=='P':
        w=1.
    elif arm=='V':
        w=0.
    return (w*e['lp']+(1-w)*e['lv']).mean()


def gradients(base,cross,o):
    # Measure upstream of the softmax and the mask to include both uses.
    def flat(loss):
        inputs=[v for pair in o.get('readouts',[(o['spatial'],o['v'])]) for v in pair]
        g=torch.autograd.grad(loss,inputs,retain_graph=True,allow_unused=True)
        g=[torch.zeros_like(v).flatten() if z is None else z.flatten() for v,z in zip(inputs,g)]
        return [torch.cat(g[i::2]) for i in range(2)]
    if not cross.requires_grad:
        return {}
    a,b=flat(base),flat(cross)
    return {key:[float(x.norm()),float(y.norm()),float(F.cosine_similarity(x,y,dim=0))]
            for key,x,y in zip(('spatial','v'),a,b)}
