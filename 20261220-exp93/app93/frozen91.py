"""Locked inference adapter for the 91 checkpoint. No native training entry points."""
from pathlib import Path
import hashlib
import torch
import torch.nn.functional as F
from edge84 import Edge84

MODEL='2435e8bc0002a091c223231c95586f026752ecfdc27d64144e800dee8e0813d1'
HEADS='06d8b87b5d0fa7abf30a09d4873a0cc5bce3c502a04fea754bd27d6ffd93aeb4'
SPM='6f5e2fefcf793761a76a6bfb8ad35489f9c203b25557673284b6d032f41043f4'
SEEDS=(84001,84002,84003)

def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1<<22),b''):
            h.update(b)
    return h.hexdigest()

def require(test,msg):
    if not test:
        raise ValueError(msg)

def read_weights(p):
    return torch.load(p,map_location='cpu',weights_only=True)

class Frozen91:
    """Eval only, FP32. Vision and language have separate projections, shared attention."""
    def __init__(self,root,spm,device='cpu'):
        import sentencepiece
        root=Path(root)
        for p,digest in [(root/'full_20.pt',MODEL),(root/'heads.pt',HEADS),(spm,SPM)]:
            require(sha(p)==digest,'91 artifact mismatch '+str(p))
        pack=read_weights(root/'full_20.pt')
        heads=read_weights(root/'heads.pt')
        require(pack['id']==heads['id'] and heads['base']==MODEL and pack['epoch']==20,'91 identity')
        self.sp=sentencepiece.SentencePieceProcessor(model_file=str(spm))
        self.w={k:v.to(device) for k,v in pack['model'].items()}
        self.edges={}
        for seed in SEEDS:
            net=Edge84()
            net.load_state_dict(heads['states']['edge'+str(seed)]['state'])
            self.edges[seed]=net.eval().requires_grad_(False).to(device)
        self.scale=self.w['auxiliary78.log_scale'].exp()
        self.bias=self.w['auxiliary78.bias']

    def tokens(self,texts,device):
        # Fairseq/XLM-R remaps unknown to 3 and ordinary SPM pieces by +1.
        tt=[]
        for s in texts:
            ids=self.sp.encode(s.lower(),out_type=int)[:62]
            require(len(ids)>0,'empty text')
            tt.append([0]+[i+1 if i else 3 for i in ids]+[2]+[1]*(62-len(ids)))
        return torch.tensor(tt,device=device)

    @torch.no_grad()
    def __call__(self,image,texts,wh,seeds=(84001,)):
        w=self.w
        n=len(image)
        require(image.shape==(n,3,384,384) and wh.shape==(n,2) and len(texts)==n,'input shape')
        def linear(x,k):
            return F.linear(x,w[k+'.weight'],w.get(k+'.bias'))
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
        sc=(F.normalize(linear(image,'vision_head'),dim=-1)*
            F.normalize(linear(words[:,0],'language_head'),dim=-1)[:,None]).sum(-1)
        z=(linear(image,'visu_proj')*(sc*self.scale).softmax(-1)[...,None]).sum(1)
        for j in range(3):
            z=linear(z,'bbox_embed.layers.'+str(j))
            if j<2:
                z=F.relu(z)
        coarse=z.sigmoid()
        base={s:self.edges[s].refine(coarse,wh,sc,self.scale,self.bias) for s in seeds}
        return dict(layers=layers,words=words,pad=pad,wh=wh,coarse=coarse,base=base,
                    response=(sc*self.scale+self.bias).sigmoid(),scores=sc)
