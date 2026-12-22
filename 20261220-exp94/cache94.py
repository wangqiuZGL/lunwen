"""Train-only feature fitting, strictly independent single-expression prediction."""
from pathlib import Path
from types import SimpleNamespace
import sys,time,json,hashlib
import torch
import torch.nn.functional as F
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(next(p for p in (HERE/'app93',HERE.parent/'exp93/app93',
                                        HERE.parent/'20261220-exp93/app93') if p.is_dir())))
from frozen91 import Frozen91,read_weights,require
from data93 import Corpus, Samples, VAL
from engine93 import loader,move
from geometry93 import overlap

cfg=SimpleNamespace(assets=Path('/root/exp92/assets'),indices=Path('/root/exp92'),
    images=Path('/root/exp91/images'),workers=5,base=Path('/root/exp93/base'),
    spm=Path('/root/exp91/assets/beit3.spm'))
cache=Path('/hy-tmp/exp94')
def save(p,d):
    tmp=p.with_suffix('.part')
    torch.save(d,tmp)
    tmp.replace(p)

def splitid(digest):
    return int(hashlib.sha256(('94-screen:'+digest).encode()).hexdigest()[:8],16)%2

@torch.no_grad()
def main():
    start=time.time()
    cache.mkdir(exist_ok=True)
    torch.manual_seed(94001)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    c=Corpus(cfg)
    spec=c.schedule('pilot')
    net=Frozen91(cfg.base,cfg.spm,device='cuda')
    proj=torch.stack([torch.linalg.qr(torch.randn(768,96)).Q for _ in range(3)])
    save(cache/'params.pt',dict(proj=proj,scale=net.scale.cpu(),bias=net.bias.cpu()))
    proj=proj.cuda()
    for k in ('pilot',)+VAL:
        path=cache/(k+'.pt')
        if path.exists():continue
        ds=Samples(c,cfg.images,spec=spec) if k=='pilot' else Samples(c,cfg.images,split=k)
        buf=None
        offset=0
        print(k,len(ds),time.time()-start,flush=True)
        for j,b in enumerate(loader(cfg,ds,32)):
            x=move(b)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                f=net(x['image'],x['text'],x['wh'])
            levels=[]
            for l,z in enumerate(f['layers']):
                y=F.layer_norm(z.float(),(768,))@proj[l]
                levels.append((y*30).round().clamp(-127,127).to(torch.int8))
            o={key:b[key] for key in ('row','query','wh','gt','id','paired')}
            o.update(text=f['words'][:,0].float(),features=torch.cat(levels,2),
                     coarse=f['coarse'].float(),edge=f['base'][84001].float(),scores=f['scores'].float())
            if k=='pilot':
                o.update(mask=x['mask'],valid=x['valid'])
            else:
                o['partition']=torch.tensor([splitid(c.rgb[int(i)]) for i in b['id']])
            if buf is None:
                buf={name:torch.empty((len(ds),)+v.shape[1:],dtype=v.dtype) for name,v in o.items()}
            n=len(b['id'])
            for name,v in o.items():
                buf[name][offset:offset+n].copy_(v.cpu())
            offset+=n
            if j%150==0:print(k,offset,round(time.time()-start),flush=True)
        assert offset==len(ds)
        if k in VAL: assert buf['row'].tolist()==c.idx[k]
        assert torch.isfinite(buf['scores']).all()
        print(k,'ready',offset,round(time.time()-start),flush=True)
        save(path,buf)
        del buf
    print('cache done',time.time()-start)
if __name__=='__main__':main()
