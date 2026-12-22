"""Optional paired training loss for experiment 96-P. No new inference path."""
import torch
from torch.nn import functional as F

def rival_mass(logits, masks, wh, count):
    if not count:
        return logits.sum()*0.
    if count % 4 or count>len(logits):
        raise ValueError("expected groups of two descriptions per target, two targets per image")
    z=logits[:count].float()
    assert z.shape==(count,784)
    w=wh[:count].float()
    assert (w.reshape(-1,4,2)==w[::4,None,:]).all()
    size=(448*w/w.amax(1,keepdim=True)).round()
    start=(448-size)//2
    grid=torch.arange(28,device=z.device)*16+8
    valid=(grid>=start[:,:,None]) & (grid<(start+size)[:,:,None])
    keep=(valid[:,1,:,None]&valid[:,0,None,:]).reshape(count,784)
    a=masks[:count].detach().float().reshape(-1,2,2,784)
    assert torch.equal(a[:,:,0],a[:,:,1])
    # Two areas exclude their shared foreground. Match the 96-P pooling support.
    diff=(a-a.flip(1)).reshape(count,784)*keep
    pos=diff.clamp_min(0)
    neg=(-diff).clamp_min(0)
    ok=(pos.sum(1)>.05)&(neg.sum(1)>.05)
    def logmass(t):
        values=(z+t.clamp_min(1.e-30).log()).masked_fill(t<=0,-torch.inf)
        # Avoid an all -inf row and nonfinite gradients when a region is empty.
        return torch.logsumexp(torch.where(ok[:,None],values,0.),1)
    # Softmax denominator and shared bias cancel exactly in the log ratio.
    per=F.softplus(logmass(neg)-logmass(pos))
    return (per*ok).sum()/ok.sum().clamp_min(1)

def loss99(out,b,arm):
    from model96 import pooled_loss
    base,metrics=pooled_loss(out,b,arm)
    if arm=='A':
        return base,metrics
    assert arm=='P'
    return base+0.125*rival_mass(out[2],b['mask'],b['wh'],b['count']),metrics

