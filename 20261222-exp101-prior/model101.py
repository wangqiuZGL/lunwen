"""Inference for 91, adapted from the local exp96 backbone95, with trained 384 weights."""
from prepare import root,source,load,sha
import sys,hashlib
import torch
import torch.nn.functional as F
sys.path.insert(0,str(root.parent/'tmp/syntax-audit-deps'))
sys.path.insert(0,str(root/'20261218-full91/app'))
from edge84 import Edge84
import sentencepiece

def require(ok,msg):
    if not ok:raise ValueError(msg)

class Model:
    def __init__(self):
        path=source/'full_20.pt'
        with path.open('rb') as f:
            h=hashlib.sha256()
            for block in iter(lambda:f.read(2**20),b''):h.update(block)
        require(h.hexdigest()=='2435e8bc0002a091c223231c95586f026752ecfdc27d64144e800dee8e0813d1','full91')
        sp=root.parent/'tmp/cpu97/beit3.spm'
        require(sha(sp.read_bytes())=='6f5e2fefcf793761a76a6bfb8ad35489f9c203b25557673284b6d032f41043f4','SPM')
        self.sp=sentencepiece.SentencePieceProcessor(model_file=str(sp))
        self.w=torch.load(path,map_location='cpu',weights_only=True,mmap=True)['model']
        self.edge=Edge84().eval()
        self.edge.load_state_dict(load(source/'heads.pt')['states']['edge84001']['state'])
        self.scale=self.w['auxiliary78.log_scale'].exp().item()
        self.bias=self.w['auxiliary78.bias'].item()

    def tokens(self,texts,device):
        # Fairseq/XLM-R remaps unknown to 3 and ordinary SPM pieces by +1.
        tt=[]
        for s in texts:
            ids=self.sp.encode(s.lower(),out_type=int)[:62]
            require(len(ids)>0,'empty text')
            tt.append([0]+[i+1 if i else 3 for i in ids]+[2]+[1]*(62-len(ids)))
        return torch.tensor(tt,device=device)

    def forward(self,image,texts,wh):
        w=self.w
        n=len(image)
        require(image.shape==(n,3,384,384) and wh.shape==(n,2) and len(texts)==n,'input shape')
        def linear(x,k):
            x0=F.linear(x,w[k+'.weight'],w.get(k+'.bias'))
            return x0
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
        for i in range(12):
            k=e+'layers.'+str(i)+'.'
            z=ways(x,k+'self_attn_layer_norm',norm)
            q,key,val=[ways(z,k+'self_attn.'+p+'_proj',linear).view(n,641,12,64).transpose(1,2)
                       for p in ('q','k','v')]
            y=F.scaled_dot_product_attention(q,key,val,attn_mask=~mask[:,None,None,:])
            y=ways(y.transpose(1,2).reshape(n,641,768),k+'self_attn.inner_attn_ln',norm)
            x=x+ways(y,k+'self_attn.out_proj',linear)
            x=x+ways(ways(x,k+'final_layer_norm',norm),k+'ffn',ffn)
        x=ways(x,e+'layer_norm',norm)
        image=x[:,1:577]
        words=x[:,577:]
        return image,words


    def encode(self,image,texts,wh):
        v,t=self.forward(image,texts,wh)
        def proj(x,k):
            return F.normalize(F.linear(x,self.w[k+'_head.weight']),dim=-1)
        score=(proj(v,'vision')*proj(t[:,0:1],'language')).sum(-1)
        return F.linear(v,self.w['visu_proj.weight'],self.w['visu_proj.bias']),score

    def predict(self,features,weights,wh,scores):
        x=(features*weights.unsqueeze(-1)).sum(1)
        for i in range(3):
            k='bbox_embed.layers.'+str(i)
            x=F.linear(x,self.w[k+'.weight'],self.w[k+'.bias'])
            x=x.relu() if i<2 else x.sigmoid()
        return x,self.edge.refine(x,wh,scores,self.scale,self.bias)
