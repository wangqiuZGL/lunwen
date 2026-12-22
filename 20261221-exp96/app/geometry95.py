import torch

def xy(x):
    return torch.cat([x[...,:2]-x[...,2:]/2,x[...,:2]+x[...,2:]/2],-1)

def overlap(a,b,giou=False):
    a,b=xy(a).clamp(0,1),xy(b).clamp(0,1)
    p,q=a.chunk(2,-1)
    r,s=b.chunk(2,-1)
    ab=(torch.minimum(q,s)-torch.maximum(p,r)).clamp_min(0).prod(-1)
    union=(q-p).prod(-1)+(s-r).prod(-1)-ab
    z=ab/union.clamp_min(1e-9)
    if giou:
        hull=(torch.maximum(q,s)-torch.minimum(p,r)).prod(-1)
        z=z-(hull-union)/hull.clamp_min(1e-9)
    return z


def clip(p,wh):
    size=(448*wh/wh.amax(1,keepdim=True)).round()
    start=((448-size)//2)/448
    z=xy(p)
    l=torch.maximum(start,z[:,:2])
    h=torch.minimum(start+size/448,z[:,2:])
    return torch.where((h>l).all(1,keepdim=True),torch.cat([(l+h)/2,h-l],1),p)

