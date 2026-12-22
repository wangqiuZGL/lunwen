"""Optional separate ablation. Select negatives by their effect on this regressor."""
import torch
from torch.nn import functional as F
from model96 import PooledGround
from geometry95 import overlap

class RivalGround(PooledGround):
    features=None
    def readout(self,ls,words,pad,wh):
        self.features=ls[-1][:16].detach() if self.training else None
        return super().readout(ls,words,pad,wh)

def probe_effect(net,features,c,g,scores,own,rival):
    # Scores outside the real canvas were masked in the original pool as well.
    with torch.no_grad():
        w=scores.softmax(-1)*(1-rival)
        alt=net.bbox_embed(net.visu_proj((w.unsqueeze(-1)*features.float()).sum(1)/
                                       w.sum(1,keepdim=True).clamp_min(1e-8))).sigmoid()
        change=overlap(alt,g,giou=True)-overlap(c,g,giou=True)
        eligible=((own.sum(1)>.05)&(rival.sum(1)>.05)&(w.sum(1)>1e-8)&(overlap(c,g)<.5))
        benefit=change.clamp(0,1)*eligible
        uniform=eligible*benefit.sum()/eligible.sum().clamp_min(1)
    return benefit,uniform,eligible

def rival_penalty(net,out,b,arm):
    n=b['count']
    z=out[2]
    if n==0:return z.new_zeros(()),z.new_zeros(5)
    assert n%4==0 and 0<n<=16 and net.features is not None
    wh=b['wh'][:n].float()
    span=(448*wh/wh.amax(1,keepdim=True)).round()
    start=((448-span)//2)/448
    keep=((net.grid>=start[:,None])&(net.grid<(start+span/448)[:,None])).all(-1)
    scores=z[:n].float().masked_fill(~keep,-1e4)
    masks=b['mask'][:n].reshape(-1,2,2,784)
    exclusive=(masks-masks.flip(1)).clamp(0,1)
    own=exclusive.reshape(n,784)*keep
    rival=exclusive.flip(1).reshape(n,784)*keep
    benefit,uniform,eligible=probe_effect(net,net.features[:n],out[0][0][:n],b['gt'][:n],scores,own,rival)
    def mass(m):
        logm=m.clamp_min(1e-20).log().masked_fill(m==0,-1e4)
        return torch.logsumexp(scores+logm,-1)
    penalty=F.softplus(mass(rival)-mass(own))
    weight=benefit if arm=='Q' else uniform
    value=(weight*penalty).mean()
    stats=torch.stack((value.detach(),eligible.float().mean(),(benefit>0).float().mean(),
                       benefit.mean(),uniform.mean()))
    return value,stats
