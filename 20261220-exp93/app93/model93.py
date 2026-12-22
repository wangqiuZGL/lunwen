"""Single-query inference. No grouping, other descriptions or annotation inputs."""
import torch
from torch import nn
import torch.nn.functional as F
from frozen91 import Frozen91, require


class LowRank(nn.Module):
    def __init__(self, width, out):
        super().__init__()
        self.down=nn.Linear(width,16,bias=False)
        self.up=nn.Linear(16,out,bias=False)
        nn.init.zeros_(self.up.weight)

    def forward(self,x):
        return self.up(self.down(x))


class Pyramid(nn.Module):
    def __init__(self,width,out):
        super().__init__()
        self.projections=nn.ModuleList(nn.Conv2d(width,256,1) for _ in range(3))
        self.merge=nn.ModuleList(nn.Sequential(nn.Conv2d(256,256,3,padding=1,bias=False),
                                              nn.GroupNorm(16,256),nn.GELU()) for _ in range(3))
        self.text=nn.Linear(width,256)
        self.spatial=nn.Conv2d(256,256,1)
        self.value=nn.Conv2d(256,out,1)
        for head in (self.spatial,self.value):
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)

    def forward(self,layers,cls):
        prev=None
        for i in (2,1,0):
            grid=layers[i].transpose(1,2).reshape(len(cls),-1,24,24)
            x=self.projections[i](grid)
            if i==2:
                x=F.avg_pool2d(x,2)
            if i==0:
                x=F.interpolate(x.float(),scale_factor=2,mode='bilinear',align_corners=False)
            if prev is not None:
                x=x+F.interpolate(prev.float(),scale_factor=2,mode='bilinear',align_corners=False)
            prev=self.merge[i](x)
            if i==1:
                dv=self.value(prev).flatten(2).transpose(1,2)
        dz=(self.spatial(prev)*self.text(cls)[:,:,None,None]).sum(1)/16
        return F.avg_pool2d(dz[:,None],2).flatten(1),dv


class Net(nn.Module):
    def __init__(self,base,spm):
        super().__init__()
        old=Frozen91(base,spm)
        self.sp=old.sp
        self.edge=old.edges[84001]
        self.names={}
        for i,(k,t) in enumerate(old.w.items()):
            name='fixed_'+str(i)
            self.names[k]=name
            self.register_buffer(name,t,persistent=False)
        self.lora=nn.ModuleDict()
        for i in range(8,12):
            for p in ('q','v'):
                for branch in ('A','B'):
                    k=f'beit3.encoder.layers.{i}.self_attn.{p}_proj.{branch}'
                    out,width=old.w[k+'.weight'].shape
                    self.lora[k.replace('.','_')]=LowRank(width,out)
        out,width=old.w['visu_proj.weight'].shape
        self.fusion=Pyramid(width,out)

    def regressor(self,p,v):
        with torch.autocast(device_type=p.device.type,enabled=False):
            z=(p.float()[...,None]*v.float()).sum(1)
            for j in range(3):
                key='bbox_embed.layers.'+str(j)
                z=F.linear(z,getattr(self,self.names[key+'.weight']),getattr(self,self.names[key+'.bias']))
                if j<2:
                    z=F.relu(z)
            return z.sigmoid()

    def delta(self):
        return {k:v.detach().cpu() for k,v in self.named_parameters() if v.requires_grad}

    @torch.no_grad()
    def restore(self,state):
        dst={k:v for k,v in self.named_parameters() if v.requires_grad}
        require(dst.keys()==state.keys(),'delta schema')
        for k,v in dst.items():
            t=state[k]
            require(t.shape==v.shape and torch.isfinite(t).all(),'delta contents')
            v.copy_(t)

    def tokens(self,texts,device):
        # Fairseq/XLM-R remaps unknown to 3 and ordinary SPM pieces by +1.
        tt=[]
        for s in texts:
            ids=self.sp.encode(s.lower(),out_type=int)[:62]
            require(len(ids)>0,'empty text')
            tt.append([0]+[i+1 if i else 3 for i in ids]+[2]+[1]*(62-len(ids)))
        return torch.tensor(tt,device=device)

    def forward(self,image,texts,wh):
        w={k:getattr(self,name) for k,name in self.names.items()}
        n=len(image)
        require(image.shape==(n,3,384,384) and wh.shape==(n,2) and len(texts)==n,'input shape')
        def linear(x,k):
            x0=F.linear(x,w[k+'.weight'],w.get(k+'.bias'))
            key=k.replace('.','_')
            return x0+self.lora[key](x) if key in self.lora else x0
        def norm(x,k):
            return F.layer_norm(x,(x.shape[-1],),w[k+'.weight'],w[k+'.bias'])
        def ways(x,k,func):
            return torch.cat((func(x[:,:577],k+'.A'),func(x[:,577:],k+'.B')),1)
        def ffn(x,k):
            z=F.gelu(linear(x,k+'.fc1'))
            return linear(norm(z,k+'.ffn_layernorm'),k+'.fc2')
        ids=self.tokens(texts,image.device)
        pad=ids.eq(1)
        mask=F.pad(pad,(577,0),value=False)
        v='beit3.vision_embed.'
        im=F.conv2d(image,w[v+'proj.weight'],w[v+'proj.bias'],stride=16).flatten(2).transpose(1,2)
        im=torch.cat((w[v+'cls_token'].expand(n,-1,-1),im),1)
        e='beit3.encoder.'
        pos=e+'embed_positions.'
        x=torch.cat((im+w[pos+'A.weight'][2:579],
                     F.embedding(ids,w['beit3.text_embed.weight'])+w[pos+'B.weight'][2:66]),1)
        x=x.masked_fill(mask[:,:,None],0.)
        layers=[]
        for i in range(12):
            k=e+'layers.'+str(i)+'.'
            z=ways(x,k+'self_attn_layer_norm',norm)
            q,key,val=[ways(z,k+'self_attn.'+p+'_proj',linear).view(n,641,12,64).transpose(1,2)
                       for p in ('q','k','v')]
            y=F.scaled_dot_product_attention(q,key,val,attn_mask=~mask[:,None,None,:])
            y=ways(y.transpose(1,2).reshape(n,641,768),k+'self_attn.inner_attn_ln',norm)
            x=x+ways(y,k+'self_attn.out_proj',linear)
            x=x+ways(ways(x,k+'final_layer_norm',norm),k+'ffn',ffn)
            if i in (3,7):
                layers.append(x[:,1:577].contiguous())
        x=ways(x,e+'layer_norm',norm)
        image=x[:,1:577]
        layers.append(image)
        words=x[:,577:]
        ds,dv=self.fusion(layers,words[:,0])
        with torch.autocast(device_type=image.device.type,enabled=False):
            image,words=image.float(),words.float()
            sc=(F.normalize(linear(image,'vision_head'),dim=-1)*
                F.normalize(linear(words[:,0],'language_head'),dim=-1)[:,None]).sum(-1)
            sc=sc+ds.float()
            scale=w['auxiliary78.log_scale'].exp()
            bias=w['auxiliary78.bias']
            spatial=sc*scale
            logits=spatial+bias
            p=spatial.softmax(-1)
            values=linear(image,'visu_proj')+dv.float()
            coarse=self.regressor(p,values)
            # Already calibrated. Share this tensor with the gradient diagnostic.
            refined=self.edge.refine(coarse,wh,spatial,torch.ones_like(scale),bias)
        return dict(p=p,v=values,coarse=coarse,box=refined,logits=logits,spatial=spatial)
