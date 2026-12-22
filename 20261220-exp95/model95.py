"""448 trainable multi-depth grounding with shared score calibration and Edge84 sides."""
import math, torch
from torch import nn
from torch.nn import functional as F
from backbone95 import Backbone
from edge95 import Edge84
from geometry95 import xy,overlap,clip

class Ground(nn.Module):
    def __init__(self,base):
        super().__init__()
        self.encoder=Backbone(base)
        self.proj=nn.ModuleList(nn.Sequential(nn.LayerNorm(768),nn.Linear(768,256)) for _ in range(3))
        self.lang=nn.Sequential(nn.LayerNorm(768),nn.Linear(768,256))
        self.words=nn.MultiheadAttention(256,8,batch_first=True)
        self.norm=nn.LayerNorm(256)
        self.seg=nn.Sequential(nn.Conv2d(256,256,3,padding=1,bias=False),nn.GroupNorm(16,256),nn.GELU(),nn.Conv2d(256,256,1))
        self.token=nn.Linear(256,256)
        self.log_scale=nn.Parameter(torch.tensor(math.log(12.)))
        self.bias=nn.Parameter(torch.tensor(-2.))
        self.loc=nn.Sequential(nn.Linear(256,256),nn.GELU(),nn.LayerNorm(256))
        self.pos=nn.Parameter(torch.randn(1,784,256)*.02)
        self.ref=nn.Linear(4,256)
        self.decode=nn.ModuleList(nn.TransformerDecoderLayer(256,8,1024,dropout=0.,batch_first=True,norm_first=True) for _ in range(4))
        self.box=nn.Sequential(nn.LayerNorm(256),nn.Linear(256,256),nn.GELU(),nn.Linear(256,4))
        self.edge=Edge84()
        a=(torch.arange(28)+.5)/28
        y,x=torch.meshgrid(a,a,indexing='ij')
        self.register_buffer('grid',torch.stack([x,y],2).view(1,784,2))
    def forward(self,image,text,wh):
        ls,words,pad=self.encoder(image,text,wh)
        txt=self.lang(words)
        cls=txt[:,0]
        x=sum(h(v) for h,v in zip(self.proj,ls))/math.sqrt(3)
        x=self.norm(x+self.words(x,txt,txt,key_padding_mask=pad,need_weights=False)[0])
        feat=self.seg(x.transpose(1,2).reshape(-1,256,28,28)).flatten(2).transpose(1,2)
        key=self.token(cls)
        loc=self.loc(x)
        with torch.autocast('cuda',enabled=False):
            sc=(F.normalize(feat.float(),dim=-1)*F.normalize(key.float(),dim=-1)[:,None]).sum(-1)
            span=(448*wh.float()/wh.amax(1,keepdim=True)).round()
            start=((448-span)//2)/448
            keep=((self.grid>=start[:,None])&(self.grid<(start+span/448)[:,None])).all(-1)
            z=sc*self.log_scale.exp()
            weight=z.masked_fill(~keep,-1e4).softmax(-1).unsqueeze(-1)
            center=(weight*self.grid).sum(1)
            size=(12*(weight*(self.grid-center[:,None]).square()).sum(1)+1e-5).sqrt().clamp(.02,.95)
            prior=torch.cat([center,size],1).detach()
            pooled=(weight*loc.float()).sum(1)
        q=(pooled+cls+self.ref(prior))[:,None]
        boxes=[]
        memory=loc+self.pos
        for layer in self.decode:
            q=layer(q,memory,memory_key_padding_mask=~keep)
            boxes.append((self.box(q[:,0]).float()+torch.logit(prior,eps=1e-4)).sigmoid())
        with torch.autocast('cuda',enabled=False):
            final=self.edge.refine(boxes[-1],wh,sc,self.log_scale.exp(),self.bias)
        return boxes,final,z+self.bias

def loss(output,b,arm):
    boxes,final,logits=output
    g=b['gt']
    def metric(box):return 5*(box-g).abs().sum(-1)+2*(1-overlap(box,g,giou=True))
    boxloss=sum(w*metric(box) for w,box in zip((.1,.2,.3,.4),boxes))+.5*metric(final)
    valid=b['valid']
    mask=b['mask']
    truth=mask/valid.clamp_min(1e-6)
    pred=logits.sigmoid()
    dice=1-(2*(pred*mask).sum(1)+1)/((pred*valid+mask).sum(1)+1)
    bce=(F.binary_cross_entropy_with_logits(logits,truth.clamp(0,1),reduction='none')*valid).sum(1)/valid.sum(1)
    main=(boxloss+dice+bce).mean()
    m=b['count']
    if not m:return main,torch.zeros(4,device=g.device)
    a=mask[:m].reshape(-1,2,2,784)
    own=(a-a.flip(1)).clamp_min(0)
    weight=own/own.sum(-1,keepdim=True).clamp_min(1e-6)
    margin=((weight-weight.flip(1))*logits[:m].reshape_as(weight)).sum(-1)
    clean=(own.sum(-1)>.05).all(-1).all(-1)
    den=clean.sum().clamp_min(1)
    avg=lambda v:(v*clean).sum()/den
    rank=avg(F.softplus(1-margin).mean((1,2)))
    weak=-torch.logsumexp(-margin,2)+math.log(2)
    switch=avg(F.softplus(2-weak.sum(1)))
    residual=(xy(final[:m])-xy(g[:m])).reshape(-1,2,2,4)
    valid_pair=(overlap(final[:m].detach(),g[:m])>=.5).view(-1,2,2).all(-1)&(margin.detach()>0).all(-1)&clean[:,None]
    dist=(residual[:,:,0]-residual[:,:,1]).abs().mean(-1)
    edge=(dist*valid_pair).sum()/valid_pair.sum().clamp_min(1)
    value=main
    if arm in ('B','C'):value=value+.25*rank
    if arm=='C':value=value+.125*switch+edge
    return value,torch.stack([rank,switch,edge,valid_pair.float().mean()]).detach()
