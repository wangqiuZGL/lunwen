"""Independent full-image views. No labels or cross-query context at inference."""
from cache94 import *
from PIL import Image
import numpy as np
from data93 import geometry,box384
from consensus82 import clip

class Flexible(Frozen91):
    def positions(self,size):
        pos=self.w['beit3.encoder.embed_positions.A.weight'][2:579]
        if size==384:return pos
        v=pos[1:].T.reshape(1,768,24,24)
        up=F.interpolate(v,size=(size//16,size//16),mode='bicubic',align_corners=False)
        return torch.cat((pos[:1],up.flatten(2)[0].T),0)
    @torch.no_grad()
    def encode(self,image,texts,pos):
        w=self.w
        n=len(image)
        cut=pos.shape[0]
        def linear(x,k):
            return F.linear(x,w[k+'.weight'],w.get(k+'.bias'))
        def norm(x,k):
            return F.layer_norm(x,(x.shape[-1],),w[k+'.weight'],w[k+'.bias'])
        def ways(x,k,func):
            return torch.cat((func(x[:,:cut],k+'.A'),func(x[:,cut:],k+'.B')),1)
        def ffn(x,k):
            z=F.gelu(linear(x,k+'.fc1'))
            return linear(norm(z,k+'.ffn_layernorm'),k+'.fc2')
        ids=self.tokens(texts,image.device)
        pad=ids.eq(1)
        mask=F.pad(pad,(cut,0),value=False)
        v='beit3.vision_embed.'
        im=F.conv2d(image,w[v+'proj.weight'],w[v+'proj.bias'],stride=16).flatten(2).transpose(1,2)
        im=torch.cat((w[v+'cls_token'].expand(n,-1,-1),im),1)
        e='beit3.encoder.'
        pe=pos
        pos=e+'embed_positions.'
        x=torch.cat((im+pe,
                     F.embedding(ids,w['beit3.text_embed.weight'])+w[pos+'B.weight'][2:66]),1)
        x=x.masked_fill(mask[:,:,None],0.)
        layers=[]
        for i in range(12):
            k=e+'layers.'+str(i)+'.'
            z=ways(x,k+'self_attn_layer_norm',norm)
            q,key,val=[ways(z,k+'self_attn.'+p+'_proj',linear).view(n,cut+64,12,64).transpose(1,2)
                       for p in ('q','k','v')]
            y=F.scaled_dot_product_attention(q,key,val,attn_mask=~mask[:,None,None,:])
            y=ways(y.transpose(1,2).reshape(n,cut+64,768),k+'self_attn.inner_attn_ln',norm)
            x=x+ways(y,k+'self_attn.out_proj',linear)
            x=x+ways(ways(x,k+'final_layer_norm',norm),k+'ffn',ffn)
            if i in (3,7):
                layers.append(x[:,1:cut].contiguous())
        x=ways(x,e+'layer_norm',norm)
        image=x[:,1:cut]
        layers.append(image)
        words=x[:,cut:]
        return image.float(),words[:,0].float()

    @torch.no_grad()
    def view(self,image,text,wh,ratio,origin):
        n=image.shape[-1]
        with torch.autocast('cuda',dtype=torch.bfloat16):
            feats,words=self.encode(image,text,self.positions(n))
        def linear(z,k):
            return F.linear(z,self.w[k+'.weight'],self.w.get(k+'.bias'))
        sc=(F.normalize(linear(feats,'vision_head'),dim=-1)*F.normalize(linear(words,'language_head'),dim=-1)[:,None]).sum(-1)
        prob=(sc*self.scale).softmax(1)
        z=(prob[...,None]*linear(feats,'visu_proj')).sum(1)
        for j in range(3):
            z=linear(z,'bbox_embed.layers.'+str(j))
            if j<2:z=F.relu(z)
        box=z.sigmoid()
        # Affine transform from canonical padded coordinates into each view.
        box=torch.cat(((box[:,:2]-origin)/ratio,box[:,2:]/ratio),1)
        g=(torch.arange(24,device=sc.device)+.5)/24
        gx,gy=torch.meshgrid(g,g,indexing='xy')
        loc=torch.stack([gx,gy],-1)[None]*ratio[:,None,None]+origin[:,None,None]
        spatial=F.grid_sample(sc.view(-1,1,n//16,n//16),2*loc-1,align_corners=False,padding_mode='border').flatten(1)
        refined=self.edges[84001].refine(box,wh,spatial,self.scale,self.bias)
        return refined,box,spatial

class Images(torch.utils.data.Dataset):
    def __init__(self,c,k,part):
        self.rows=c.val[k]
        self.ids=[i for i,r in enumerate(self.rows) if splitid(c.rgb[r['image_id']])==part]
        self.rgb=c.rgb
    def __len__(self):return len(self.ids)
    def __getitem__(self,j):
        i=self.ids[j]
        r=self.rows[i]
        imid=r['image_id']
        with Image.open(cfg.images/('COCO_train2014_%012d.jpg'%imid)) as f:
            im=f.convert('RGB')
        assert im.size==(r['width'],r['height']) and hashlib.sha256(str(im.size).encode()+im.tobytes()).hexdigest()==self.rgb[imid]
        s,_,_,l,t=geometry(r)
        x=dict(i=i,wh=torch.tensor(im.size),text=r['expressions'][0])
        for longest,canvas in ((368,384),(448,448)):
            scale=longest/max(im.size)
            w,h=[round(m*scale) for m in im.size]
            left,top=(canvas-w)//2,(canvas-h)//2
            a=torch.from_numpy(np.asarray(im.resize((w,h),Image.Resampling.BILINEAR)).copy()).float()/255
            z=(a-torch.tensor([.485,.456,.406]))/torch.tensor([.229,.224,.225])
            y=F.pad(z.permute(2,0,1),(left,canvas-left-w,top,canvas-top-h))
            ratio=384*scale/s/canvas
            origin=torch.tensor([left,top])/canvas-torch.tensor([l,t])/384*ratio
            x[str(longest)]=y,torch.tensor([ratio,ratio]),origin
        return x

@torch.no_grad()
def run(part):
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.set_num_threads(2)
    tic=time.time()
    c=Corpus(cfg)
    net=Flexible(cfg.base,cfg.spm,device='cuda')
    for k in VAL:
        dest=cache/f'views{part}_{k}.pt'
        if dest.exists():continue
        ds=Images(c,k,part)
        store={key:[] for key in ('368','448')}
        print(part,k,len(ds),round(time.time()-tic),flush=True)
        order=[]
        for j,b in enumerate(loader(cfg,ds,32)):
            order.extend(b['i'].tolist())
            wh=b['wh'].cuda()
            for key in store:
                x,r,o=[z.cuda(non_blocking=True) for z in b[key]]
                box,raw,sc=net.view(x,b['text'],wh,r,o)
                assert torch.isfinite(box).all()
                store[key].append(torch.cat([box,raw,sc],1).cpu())
            if j%80==0:print(k,j*32,round(time.time()-tic),flush=True)
        assert order==ds.ids
        pack={key:torch.cat(items) for key,items in store.items()}
        pack['row']=torch.tensor([c.idx[k][i] for i in order])
        save(dest,pack)
    print('done',part,time.time()-tic)
if __name__=='__main__':
    run(int(sys.argv[1]))
