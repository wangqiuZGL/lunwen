"""Frozen S spatial readout. All coordinates are in the 384-pixel padded frame."""
import torch
from torch import nn

def xy(b):
    return torch.cat((b[:,:2]-b[:,2:]/2,b[:,:2]+b[:,2:]/2),1)

def iou(b,t):
    a,c=xy(b).clamp(0,1),xy(t)
    inter=(torch.minimum(a[:,2:],c[:,2:])-torch.maximum(a[:,:2],c[:,:2])).clamp(min=0).prod(1)
    return inter/((a[:,2:]-a[:,:2]).prod(1)+(c[:,2:]-c[:,:2]).prod(1)-inter).clamp_min(1e-12)

def features(b,w,valid,mode='spatial'):
    assert w.shape==valid.shape==(len(b),576) and b.shape==(len(b),4)
    assert torch.isfinite(w).all() and (w>=0).all() and (valid.sum(1)>0).all()
    grid=(torch.arange(24,device=b.device)+.5)/24
    y,x=torch.meshgrid(grid,grid,indexing='ij')
    r=(torch.stack((x,y),-1).reshape(1,576,2)-b[:,None,:2])/b[:,None,2:].clamp_min(1/24)
    if mode=='shuffle':
        # Same valid footprint and weight histogram, independent permutation per row.
        gen=torch.Generator().manual_seed(824)
        w=w.clone()
        for j in range(len(b)):
            ids=torch.where(valid[j]>0)[0]
            w[j,ids]=w[j,ids[torch.randperm(len(ids),generator=gen)]]
    w=w*valid
    assert (w.sum(1)>0).all()
    w=w/w.sum(1,keepdim=True)
    def moments(p):
        mass=p.sum(1,keepdim=True)
        p=p.unsqueeze(-1)/mass.unsqueeze(-1).clamp_min(1e-20)
        mu=(p*r).sum(1)
        sd=(p*(r-mu[:,None]).square()).sum(1).sqrt()
        return torch.cat([mu,sd,mass],1).clamp(-4,4)
    local=moments(w*torch.exp(-2*r.square().sum(-1)))
    global_=moments(w)
    if mode=='box': local,global_=local*0,global_*0
    elif mode=='global': local=local*0
    elif mode not in ('spatial','shuffle'): raise ValueError(mode)
    return torch.cat((b,local,global_),1)

class Readout82(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(14,32),nn.GELU(),nn.Linear(32,4))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
    def forward(self,feat):
        c,s=feat[:,:2],feat[:,2:4]
        d=self.net(feat).tanh()
        return torch.cat(((c+.25*s*d[:,:2]).clamp(0,1),(s*torch.exp(.35*d[:,2:])).clamp(1e-8,1)),1)
    def refine(self,box,weights,valid):
        return self(features(box,weights,valid))

