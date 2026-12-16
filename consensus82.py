"""Inference only. Normalized cx,cy,w,h in the original padded 384 frame."""
import torch
from readout82 import xy

def overlap(a,b):
    a,b=xy(a).clamp(0,1),xy(b).clamp(0,1)
    inter=(torch.minimum(a[:,2:],b[:,2:])-torch.maximum(a[:,:2],b[:,:2])).clamp_min(0).prod(1)
    return inter/((a[:,2:]-a[:,:2]).prod(1)+(b[:,2:]-b[:,:2]).prod(1)-inter).clamp_min(1e-12)

def clip(p,wh):
    size=(384*wh/wh.amax(1,keepdim=True)).round()
    start=((384-size)//2)/384
    z=xy(p)
    l=torch.maximum(start,z[:,:2])
    h=torch.minimum(start+size/384,z[:,2:])
    return torch.where((h>l).all(1,keepdim=True),torch.cat([(l+h)/2,h-l],1),p)

class Consensus82(torch.nn.Module):
    def forward(self,anchor,other,wh):
        assert anchor.shape==other.shape==(len(wh),4)
        assert torch.isfinite(anchor).all() and torch.isfinite(other).all() and (wh>0).all()
        accept=overlap(anchor,other)>=.5
        return clip(torch.where(accept[:,None],(anchor+other)/2,anchor),wh)

