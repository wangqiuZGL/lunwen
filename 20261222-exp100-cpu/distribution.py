"""Single-expression residual model. No ground truth is accepted by the predictor."""
import torch
from torch import nn

def corners(b):
    return torch.cat((b[:,:2]-.5*b[:,2:],b[:,:2]+.5*b[:,2:]),1)

def canvas(wh):
    w=wh.double()
    span=(448*w/w.amax(1,keepdim=True)).round()
    left=(448-span)//2
    return (left/448).float(),((left+span)/448).float()

def outward(b):
    return b[:,2:].repeat(1,2)*b.new_tensor([-1,-1,1,1])

def features(b,coarse,wh,z):
    assert b.shape==coarse.shape==(len(z),4) and z.shape[1]==784
    assert torch.isfinite(z).all() and (b[:,2:]>0).all()
    low,high=canvas(wh)
    # Order x-,y-,x+,y+. All features use the current side as the origin.
    scale=b[:,2:].clamp_min(1/448)
    grid=torch.arange(28,dtype=b.dtype,device=b.device)
    coverage=(torch.minimum(grid+1,high[:,:,None]*28)-torch.maximum(grid,low[:,:,None]*28)).clamp(0,1)
    center=(grid+.5)/28
    dist=((center-b[:,:2,None]).abs()-scale[:,:,None]/2).clamp_min(0)
    window=coverage*torch.exp(-.5*(dist/(.25*scale[:,:,None]+.5/28)).square())
    p=z.reshape(-1,28,28).sigmoid()*window[:,1,:,None]*window[:,0,None,:]
    slices=torch.stack([p.sum(1),p.sum(2)],1)
    bins=torch.cat([slices,slices.flip(-1)],1)
    total=bins.sum(2,keepdim=True).clamp_min(1e-12)
    w=bins/total
    bound=torch.cat([corners(b)[:,:2],1-corners(b)[:,2:]],1)
    axis=scale.repeat(1,2)
    norm=axis.clamp_min(1/28)
    relative=(bound[:,:,None]-center)/norm[:,:,None]
    avg=(relative*w).sum(2)
    sd=((relative-avg[:,:,None]).square()*w).sum(2).sqrt()
    q=torch.tensor([.01,.025,.05,.10,.25,.50],device=b.device,dtype=b.dtype)
    cdf=w.cumsum(2)
    ids=torch.searchsorted(cdf.contiguous(),q.expand(*w.shape[:2],-1).contiguous()).clamp_max(27)
    part=torch.gather(w,2,ids)
    prev=torch.gather(cdf,2,ids)-part
    quantiles=(ids.float()+((q-prev)/part.clamp_min(1e-8)).clamp(0,1))/28
    shifts=(bound[:,:,None]-quantiles)/norm[:,:,None]
    activation=p.amax((1,2))[:,None].expand_as(axis)
    ratio=total.squeeze(2)/(784*scale.prod(1,keepdim=True))
    outside=(w*((bound[:,:,None]*28-grid).clamp(0,1))).sum(2)
    dynamic=torch.cat([shifts,torch.stack([avg,sd,activation,ratio,outside,w.amax(2)],2)],2).clamp(-2,2)
    border=torch.cat([low,1-high],1)
    extent=(corners(b)-corners(coarse))/outward(b).abs().clamp_min(1/28)*b.new_tensor([-1,-1,1,1])
    orientation=torch.eye(4,device=b.device).expand(len(b),-1,-1)
    geom=torch.cat([orientation,torch.stack([axis,axis.log(),axis.flip(1).log(),bound,
        ((bound-border)/norm).clamp(0,2),extent.clamp(-1,1),1/(1+axis*28)],2)],2)
    assert torch.isfinite(dynamic).all() and torch.isfinite(geom).all()
    return geom,dynamic

class Head(nn.Module):
    def __init__(self,n):
        super().__init__()
        self.local=nn.Sequential(nn.Linear(n,32),nn.SiLU(),nn.Linear(32,16),nn.SiLU())
        self.fuse=nn.Sequential(nn.Linear(48,16),nn.SiLU(),nn.Linear(16,1))
        nn.init.zeros_(self.fuse[-1].weight)
        nn.init.zeros_(self.fuse[-1].bias)

    def forward(self,x):
        u=self.local(x)
        y=torch.cat([u,u.roll(2,1),u.mean(1,keepdim=True).expand_as(u)],2)
        return .20*self.fuse(y).squeeze(-1).tanh()

def correct(b,wh,shift):
    assert shift.shape==b.shape and shift.abs().max()<=.200001
    a=corners(b)+outward(b)*shift
    lo,hi=canvas(wh)
    x,y=torch.maximum(a[:,:2],lo),torch.minimum(a[:,2:],hi)
    assert (y>x).all()
    return torch.cat([.5*(x+y),y-x],1)
