import torch, sentencepiece
from torch import nn
from torch.nn import functional as F
from helpers import require,read_weights,sha
from pathlib import Path
class LowRank(nn.Module):
    def __init__(self, width, out):
        super().__init__()
        self.down=nn.Linear(width,32,bias=False)
        self.up=nn.Linear(32,out,bias=False)
        nn.init.zeros_(self.up.weight)

    def forward(self,x):
        return self.up(self.down(x))



class Backbone(nn.Module):
    def __init__(self,assets):
        super().__init__()
        path=assets/'beit3_base_indomain_patch16_224.pth'
        require(sha(path)=='6bd34b5c94c5eb8f887756db0ac6c65e0a8ecc8d55fb08e3099e8f55838c1818','initial weights')
        require(sha(assets/'beit3.spm')=='6f5e2fefcf793761a76a6bfb8ad35489f9c203b25557673284b6d032f41043f4','SPM')
        self.sp=sentencepiece.SentencePieceProcessor(model_file=str(assets/'beit3.spm'))
        w=read_weights(path)['model']
        k='beit3.encoder.embed_positions.A.weight'
        old=w[k].float()
        grid=F.interpolate(old[3:].T.reshape(1,768,14,14),size=28,mode='bicubic',align_corners=False)
        w[k]=torch.cat([old[:3],grid.flatten(2)[0].T])
        self.names={}
        for i,(k,v) in enumerate(w.items()):
            if k.startswith('beit3.'):
                self.names[k]='fixed'+str(i)
                self.register_buffer(self.names[k],v.float(),persistent=False)
        self.lora=nn.ModuleDict()
        for i in range(12):
            for proj in ('q','k','v','out'):
                for branch in ('A','B'):
                    name=f'beit3.encoder.layers.{i}.self_attn.{proj}_proj.{branch}'
                    assert w[name+'.weight'].shape==(768,768)
                    self.lora[name.replace('.','_')]=LowRank(768,768)

    def tokens(self,texts,device):
        # Fairseq/XLM-R remaps unknown to 3 and ordinary SPM pieces by +1.
        tt=[]
        for s in texts:
            ids=self.sp.encode(s.lower(),out_type=int)[:18]
            require(len(ids)>0,'empty text')
            tt.append([0]+[i+1 if i else 3 for i in ids]+[2]+[1]*(18-len(ids)))
        return torch.tensor(tt,device=device)

    def forward(self,image,texts,wh):
        w={k:getattr(self,name) for k,name in self.names.items()}
        n=len(image)
        require(image.shape==(n,3,448,448) and wh.shape==(n,2) and len(texts)==n,'input shape')
        def linear(x,k):
            x0=F.linear(x,w[k+'.weight'],w.get(k+'.bias'))
            key=k.replace('.','_')
            return x0+self.lora[key](x) if key in self.lora else x0
        def norm(x,k):
            return F.layer_norm(x,(x.shape[-1],),w[k+'.weight'],w[k+'.bias'])
        def ways(x,k,func):
            return torch.cat((func(x[:,:785],k+'.A'),func(x[:,785:],k+'.B')),1)
        def ffn(x,k):
            z=F.gelu(linear(x,k+'.fc1'))
            return linear(norm(z,k+'.ffn_layernorm'),k+'.fc2')
        ids=self.tokens(texts,image.device)
        pad=ids.eq(1)
        mask=F.pad(pad,(785,0),value=False)
        v='beit3.vision_embed.'
        im=F.conv2d(image,w[v+'proj.weight'],w[v+'proj.bias'],stride=16).flatten(2).transpose(1,2)
        im=torch.cat((w[v+'cls_token'].expand(n,-1,-1),im),1)
        e='beit3.encoder.'
        pos=e+'embed_positions.'
        x=torch.cat((im+w[pos+'A.weight'][2:787],
                     F.embedding(ids,w['beit3.text_embed.weight'])+w[pos+'B.weight'][2:22]),1)
        x=x.masked_fill(mask[:,:,None],0.)
        layers=[]
        for i in range(12):
            k=e+'layers.'+str(i)+'.'
            z=ways(x,k+'self_attn_layer_norm',norm)
            q,key,val=[ways(z,k+'self_attn.'+p+'_proj',linear).view(n,805,12,64).transpose(1,2)
                       for p in ('q','k','v')]
            y=F.scaled_dot_product_attention(q,key,val,attn_mask=~mask[:,None,None,:])
            y=ways(y.transpose(1,2).reshape(n,805,768),k+'self_attn.inner_attn_ln',norm)
            x=x+ways(y,k+'self_attn.out_proj',linear)
            x=x+ways(ways(x,k+'final_layer_norm',norm),k+'ffn',ffn)
            if i in (3,7):
                layers.append(x[:,1:785].contiguous())
        x=ways(x,e+'layer_norm',norm)
        image=x[:,1:785]
        layers.append(image)
        words=x[:,785:]
        return layers,words,pad
