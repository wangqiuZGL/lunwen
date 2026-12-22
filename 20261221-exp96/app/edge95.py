"""Box-relative calibrated evidence, ordered L,T,R,B. One image, one encoder pass."""
import torch
from torch import nn
import torch.nn.functional as F
from geometry95 import xy
from geometry95 import clip

def sample(box,wh,score,scale,bias,mode='edge'):
    # Only model outputs and image sizes go into this function.
    wh=wh.double()
    size=(448*wh/wh.amax(1,keepdim=True)).round()
    start=((448-size)//2)
    grid=torch.arange(28,device=box.device)*16
    frac=(torch.minimum(grid+16,(start+size)[:,:,None])-torch.maximum(grid,start[:,:,None])).clamp(0,16)/16
    valid=(frac[:,1,:,None]*frac[:,0,None,:]).float()
    z=score.float().reshape(-1,28,28)*scale
    region=(z+bias).sigmoid()
    if mode=='shuffle':
        # Rotate response relative to the predicted box, keep canvas mask intact.
        region=region.flip((1,2))
    if mode=='geometry':region=torch.zeros_like(region)
    if mode=='softmax':region=(z-z.amax((1,2),keepdim=True)).exp()
    planes=torch.stack([region*valid,valid],1)
    sides=xy(box)
    extent=box[:,2:].repeat(1,2)
    direction=box.new_tensor([-1,-1,1,1])
    # sample 13 parallel lines starting inside the box, 12 points per line
    offsets=torch.linspace(-.5,.5,13,device=box.device)
    along=(torch.arange(12,device=box.device)+.5)/12
    normal=sides[:,:,None,None]+(direction*extent.clamp_min(1/12))[:,:,None,None]*offsets[None,None,:,None]
    tang=(sides[:,:2].flip(1)[:,:,None,None]+box[:,2:].flip(1)[:,:,None,None]*along).repeat(1,2,1,1)
    normal,tang=torch.broadcast_tensors(normal,tang)
    vertical=torch.tensor([True,False,True,False],device=box.device)[None,:,None,None]
    coords=torch.stack([torch.where(vertical,normal,tang),torch.where(vertical,tang,normal)],-1)
    patches=F.grid_sample(planes,2*coords.flatten(1,2)-1,align_corners=False).reshape(-1,2,4,13,12)
    mean=patches.mean(-1)
    profile=mean[:,0]/mean[:,1].clamp_min(.01)
    signal=torch.cat((profile,profile[:,:,:-1]-profile[:,:,1:],mean[:,1],patches[:,0].amax(-1)),2)
    code=torch.eye(4,device=box.device)[None].expand(len(box),-1,-1)
    return torch.cat([signal,code,box[:,None,:].expand(-1,4,-1)],2)

class Edge84(nn.Module):
    def __init__(self):
        super().__init__()
        self.shared=nn.Sequential(nn.Linear(59,48),nn.GELU(),nn.Linear(48,16),nn.GELU())
        self.delta=nn.Linear(48,1)
        nn.init.zeros_(self.delta.weight)
        nn.init.zeros_(self.delta.bias)
    def forward(self,profiles,box):
        f=self.shared(profiles)
        joint=torch.cat((f,f.roll(2,1),f.mean(1,keepdim=True).expand_as(f)),2)
        shift=.25*self.delta(joint).squeeze(-1).tanh()*box[:,2:].repeat(1,2)
        lo,hi=shift[:,:2],shift[:,2:]
        return torch.cat((box[:,:2]+(hi-lo)/2,box[:,2:]+lo+hi),1)
    def refine(self,box,wh,scores,scale,bias):
        return clip(self(sample(box,wh,scores,scale,bias),box),wh.double()).float()

