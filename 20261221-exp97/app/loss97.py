"""Training-only side supervision. Original 96-P model and loss remain unchanged."""
import torch
from torch.nn import functional as F
from geometry95 import xy,overlap
from model96 import pooled_loss
from edge95 import sample

from rival97 import rival_penalty
SIDES=('R','S','D')
ARMS=SIDES+('Q','U')
COEFF=1.0
BETA=.10

def targets(coarse,gt):
    # Use the exact pre-clip travel bound in Edge84.forward. No score, scale or label
    # gradient can change the assignment. Width/height normalization has a one-patch floor.
    with torch.no_grad():
        raw=coarse.detach().float()
        c=xy(raw)
        truth=xy(gt.float())
        cap=.25*raw[:,2:].repeat(1,2)
        delta=truth-c
        local=delta.clamp(-cap,cap)
        outside=delta-local
        scale=gt[:,2:].float().repeat(1,2).clamp_min(1/28)
        trust=(2*overlap(raw,gt.float())).clamp(0,1)
        return c+outside,c+local,scale,trust,delta.abs()>cap

def penalties(coarse,refined_detached_input,gt,arm):
    assert arm in SIDES
    overflow_target,local_target,scale,trust,out=targets(coarse,gt)
    def cost(x,t):
        error=(xy(x)-t)/scale
        h=F.smooth_l1_loss(error,torch.zeros_like(error),reduction='none',beta=BETA)
        return (trust*h.mean(1)).mean()
    gross=cost(coarse,overflow_target if arm=='R' else xy(gt))
    local=coarse.new_zeros(()) if arm=='S' else cost(refined_detached_input,local_target)
    stats=torch.stack([gross.detach(),local.detach(),trust.mean(),out.float().mean(),
                       (out.any(1)&~out.all(1)).float().mean()])
    return gross+local,stats

def auxiliary(edge,out,b,arm):
    coarse=out[0][0]
    detached=None
    if arm!='S':
        # This is an extra training-only evaluation of the existing edge head.
        # z already includes scale and bias. No gradient flows back to the mask or coarse box here.
        with torch.no_grad():
            raw=coarse.detach()
            z=out[2].detach()
            profiles=sample(raw,b['wh'],z,1.,0.)
        detached=edge(profiles,raw)  # before image clipping, in 448 canvas coordinates
    return penalties(coarse,detached,b['gt'],arm)

class Loss97:
    def __init__(self,net):
        self.net=net
        self.reset()

    def reset(self):
        self.total=None
        self.n=0

    def __call__(self,out,b,arm):
        if arm in ('A','P'):
            return pooled_loss(out,b,arm)
        assert arm in ARMS
        original,terms=pooled_loss(out,b,'P')
        with torch.autocast('cuda',enabled=False):
            if arm in SIDES:
                extra,s=auxiliary(self.net.edge,out,b,arm)
                self.names=('coarse_aux','edge_aux','mean_trust','overflow_side_rate','mixed_box_rate')
            else:
                extra,s=rival_penalty(self.net,out,b,arm)
                self.names=('rival_aux','eligible_fraction','active_fraction','benefit_mean','uniform_mean')
        self.total=s if self.total is None else self.total+s
        self.n+=1
        return original+COEFF*extra,terms

    def report(self):
        assert self.n==710
        avg=(self.total/self.n).tolist()
        return dict(zip(self.names,avg))
