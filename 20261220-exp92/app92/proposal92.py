"""Single-expression predictions. Annotations only enter match() and loss()."""
import math
import torch
from torch import nn
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment
from frozen91 import require

K,D=8,256
def mlp(a,b,c):
    return nn.Sequential(nn.Linear(a,b),nn.GELU(),nn.Linear(b,c))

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

def canvas(wh):
    wh=wh.double()
    size=(384*wh/wh.amax(1,keepdim=True)).round()
    return ((384-size)//2/384).float(),(size/384).float()

def grid(n,x):
    a=(torch.arange(n,device=x.device)+.5)/n
    y,u=torch.meshgrid(a,a,indexing='ij')
    return torch.stack([u,y],-1)

def regions(boxes,n):
    # Soft rectangle. Differentiable outer ring for context.
    z=(grid(n,boxes)-boxes[:,:,None,None,:2]).abs()
    return ((boxes[:,:,None,None,2:]/2-z)*n*3).sigmoid().prod(-1)

class Decoder(nn.Module):
    """8 heads x 3 levels x 4 sampling points per query, implemented in PyTorch."""
    def __init__(self):
        super().__init__()
        self.self_attn=nn.MultiheadAttention(D,8,batch_first=True)
        self.norm=nn.ModuleList(nn.LayerNorm(D) for _ in range(3))
        self.offset=nn.Linear(D,8*3*4*2)
        self.weights=nn.Linear(D,8*3*4)
        self.out=nn.Linear(D,D)
        self.ff=mlp(D,1024,D)
        self.move=nn.Linear(D,4)
        nn.init.zeros_(self.move.weight)
        nn.init.zeros_(self.move.bias)

    def forward(self,x,ref,levels):
        b,k,_=x.shape
        x=self.norm[0](x+self.self_attn(x,x,x,need_weights=False)[0])
        offset=self.offset(x).reshape(b,k,8,3,4,2).tanh()
        weights=self.weights(x).reshape(b,k,8,12).softmax(-1).reshape(b,k,8,3,4)
        loc=ref[:,:,None,None,None,:2]+offset*ref[:,:,None,None,None,2:]
        result=0
        for i,f in enumerate(levels):
            h=f.shape[-1]
            v=f.reshape(b*8,D//8,h,h)
            g=loc[:,:,:,i].transpose(1,2).reshape(b*8,k,4,2)
            a=F.grid_sample(v,2*g-1,align_corners=False)
            a=a.reshape(b,8,D//8,k,4).permute(0,3,1,4,2)
            result=result+(a*weights[:,:,:,i,:,None]).sum(3)
        x=self.norm[1](x+self.out(result.flatten(2)))
        return self.norm[2](x+self.ff(x)),self.move(x)

class Proposals(nn.Module):
    def __init__(self):
        super().__init__()
        self.project=nn.ModuleList(nn.Sequential(nn.LayerNorm(768),nn.Linear(768,D)) for _ in range(3))
        self.pyramid=nn.ModuleList(nn.Sequential(nn.Conv2d(D,D,3,padding=1,groups=D),nn.Conv2d(D,D,1),
                                                  nn.GroupNorm(16,D),nn.GELU()) for _ in range(3))
        self.pos=nn.Linear(2,D)
        self.query=nn.Embedding(K,D)
        self.text=nn.Sequential(nn.LayerNorm(768),nn.Linear(768,D))
        self.dec=nn.ModuleList(Decoder() for _ in range(3))
        self.mask=nn.Linear(D,D)
        self.object=nn.Linear(D,1)
        self.word=nn.MultiheadAttention(D,8,batch_first=True)
        self.desc=nn.Sequential(nn.LayerNorm(D*5+7),mlp(D*5+7,D,128))
        self.match=nn.Linear(128,1)
        init=torch.tensor([[(i%4+.5)/4,(i//4+.5)/2,.30,.48] for i in range(8)])
        self.ref=nn.Parameter(torch.logit(init))

    def levels(self,inputs,start,span):
        b=len(start)
        maps=[p(f).transpose(1,2).reshape(b,D,24,24) for p,f in zip(self.project,inputs)]
        out=[]
        for i,n in ((2,12),(1,24),(0,48)):
            val=F.interpolate(maps[i],size=(n,n),mode='bilinear',align_corners=False)
            if out:
                val=val+F.interpolate(out[-1],scale_factor=2,mode='bilinear',align_corners=False)
            g=grid(n,start)
            valid=((g>=start[:,None,None])&(g<=(start+span)[:,None,None])).all(-1)
            f=self.pyramid[i](val)+self.pos(g).permute(2,0,1)
            out.append(f*valid[:,None])
        return out[::-1]

    def forward(self,f,seeds=(84001,)):
        start,span=canvas(f['wh'])
        b=len(start)
        levels=self.levels(f['layers'],start,span)
        words=self.text(f['words'])
        x=self.query.weight[None].expand(b,-1,-1)+words[:,:1]
        raw=self.ref[None].expand(b,-1,-1)
        def decode(a):
            c,v=a.sigmoid().chunk(2,-1)
            lo=(c-v/2).clamp_min(0)
            hi=(c+v/2).clamp_max(1)
            return torch.cat([start[:,None]+(lo+hi)*span[:,None]/2,
                              (hi-lo).clamp_min(.001)*span[:,None]],-1)
        for decoder in self.dec:
            x,delta=decoder(x,decode(raw),levels)
            raw=raw+delta
        boxes=decode(raw)
        masks=torch.einsum('bkd,bdhw->bkhw',self.mask(x),levels[0])/math.sqrt(D)
        obj=self.object(x).squeeze(-1)
        old=F.interpolate(f['response'].reshape(b,1,24,24),scale_factor=2,mode='bilinear',align_corners=False)
        def features(box,mask,quality):
            area=regions(box,48)
            inner=mask*area
            ring=(regions(box*box.new_tensor([1.,1.,1.6,1.6]),48)-area).clamp_min(0)
            def pool(r,v):
                return torch.bmm(F.normalize(r.flatten(2),p=1,dim=-1),v.flatten(2).transpose(1,2))
            inside=pool(inner,levels[0])
            context=pool(ring,levels[0])
            language=self.word(inside,words,words,key_padding_mask=f['pad'],need_weights=False)[0]
            cls=words[:,:1].expand_as(inside)
            z=torch.cat([inside,context,language,language*inside,cls,box,quality[...,None],
                         pool(inner,old),pool(area,mask.mean(1,keepdim=True))],-1)
            return self.desc(z)
        feat=features(boxes,masks.sigmoid(),obj.sigmoid())
        # Identical readout for all old heads, without affecting their exact boxes.
        anchors={s:features(f['base'][s][:,None],old,old.new_ones(b,1)) for s in seeds}
        return dict(boxes=boxes,masks=masks,quality=obj,features=feat,anchor=anchors,
                    score=self.match(feat).squeeze(-1))

def match(out,t):
    # Matching targets are the referenced object, its paired rival if present, and known instances.
    p,g=out['boxes'],t['boxes']
    m,y=out['masks'].sigmoid().flatten(2),t['masks'].flatten(2)
    dice=1-(2*torch.bmm(m,y.transpose(1,2))+1)/(m.sum(-1)[:,:,None]+y.sum(-1)[:,None]+1)
    cost=5*torch.cdist(p,g,p=1)+2*(1-overlap(p[:,:,None],g[:,None],True))+dice
    idx=torch.full(p.shape[:2],-1,dtype=torch.long)
    for i,(a,n) in enumerate(zip(cost.detach().cpu().numpy(),t['count'].tolist())):
        require(1<=n<=K,'object count')
        row,col=linear_sum_assignment(a[:,:n])
        idx[i,col]=torch.from_numpy(row)
    return idx.to(p.device),cost

def loss(out,t):
    idx,cost=match(out,t)
    i,j=torch.where(idx>=0)
    k=idx[i,j]
    u=overlap(out['boxes'][i,k].detach(),t['boxes'][i,j])
    quality=F.binary_cross_entropy_with_logits(out['quality'][i,k],u)
    pixel=F.binary_cross_entropy_with_logits(out['masks'][i,k],t['masks'][i,j])
    # All other assigned targets are confirmed alternatives. Unknown slots have no negative labels.
    scores=out['score'].gather(1,idx.clamp_min(0)).masked_fill(idx<0,-1e4)
    single=-scores.log_softmax(-1)[:,0].mean()
    return dict(localize=cost[i,k,j].mean(),quality=quality,pixel=pixel,single=single)
