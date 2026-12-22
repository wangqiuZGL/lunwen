"""Change only the coarse box readout of 95-C. Loss is still supervised per image."""
import math
import torch
from torch import nn
from torch.nn import functional as F
from model95 import Ground,loss as reference_loss

class PooledGround(Ground):
    def __init__(self,base):
        # Preserve random number consumption and initialization of all shared modules.
        super().__init__(base)
        for name in ('loc','pos','ref','decode','box'):
            delattr(self,name)
        self.visu_proj=nn.Linear(768,768)
        self.bbox_embed=nn.Sequential(nn.Linear(768,768),nn.ReLU(),nn.Linear(768,768),nn.ReLU(),nn.Linear(768,4))

    def weights_and_logits(self,ls,words,pad,wh):
        txt=self.lang(words)
        x=sum(h(v) for h,v in zip(self.proj,ls))/math.sqrt(3)
        x=self.norm(x+self.words(x,txt,txt,key_padding_mask=pad,need_weights=False)[0])
        feat=self.seg(x.transpose(1,2).reshape(-1,256,28,28)).flatten(2).transpose(1,2)
        key=self.token(txt[:,0])
        with torch.autocast('cuda',enabled=False):
            sc=(F.normalize(feat.float(),dim=-1)*F.normalize(key.float(),dim=-1)[:,None]).sum(-1)
            span=(448*wh.float()/wh.amax(1,keepdim=True)).round()
            start=((448-span)//2)/448
            keep=((self.grid>=start[:,None])&(self.grid<(start+span/448)[:,None])).all(-1)
            z=sc*self.log_scale.exp()
            weight=z.masked_fill(~keep,-1e4).softmax(-1).unsqueeze(-1)
        return weight,sc,z+self.bias

    def readout(self,ls,words,pad,wh):
        weight,sc,logits=self.weights_and_logits(ls,words,pad,wh)
        # Sum before the affine transform: sum(weights)=1, no 784x768 projection needed.
        with torch.autocast('cuda',enabled=False):
            pooled=(weight*ls[-1].float()).sum(1)
            coarse=self.bbox_embed(self.visu_proj(pooled)).sigmoid()
            final=self.edge.refine(coarse,wh,sc,self.log_scale.exp(),self.bias)
        return [coarse],final,logits

    def forward(self,image,text,wh):
        return self.readout(*self.encoder(image,text,wh),wh)

def pooled_loss(out,b,arm):
    # train.train_epoch uses 'A' for its base term and 'P' for the full loss.
    assert arm in ('A','P') and len(out[0])==1
    # One coarse box carries the same total weight as the four 95 decoder outputs.
    return reference_loss(([out[0][0]]*4,out[1],out[2]),b,'C' if arm=='P' else 'A')
