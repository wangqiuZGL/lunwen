"""Two training snapshots of the SAME clean run. One average-weight forward per expression."""
from views94 import *
from frozen91 import sha
from measure94 import interval
from data93 import checked
from statistics import mean
from collections import defaultdict
@torch.no_grad()
def run():
    torch.set_num_threads(3)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    base=cfg.base
    old=Path('/root/exp91/full91_S/full_14.pt')
    assert sha(old)=='21cd51edf8df8ef6e82a020d8276513b1f3d05995fc0a62dfebeb6a723697e73'
    z=read_weights(old)
    assert z['id']==read_weights(base/'heads.pt')['id'] and z['stage']=='full' and z['epoch']==14
    net=Flexible(base,cfg.spm,device='cuda')
    assert net.w.keys()==z['model'].keys()
    for k,v in net.w.items():
        p=z['model'][k].to(v.device)
        if v.is_floating_point(): v.lerp_(p,.5)
        else: assert torch.equal(v,p)
    del z
    net.scale=net.w['auxiliary78.log_scale'].exp()
    net.bias=net.w['auxiliary78.bias']
    c=Corpus(cfg)
    start=time.time()
    for k in VAL:
        ds=Samples(c,cfg.images,split=k)
        boxes=[]
        for j,b in enumerate(loader(cfg,ds,32)):
            wh=b['wh'].cuda()
            box,_,_=net.view(b['image'].cuda(),b['text'],wh,torch.ones_like(wh,dtype=torch.float32),
                             torch.zeros_like(wh,dtype=torch.float32))
            boxes.append(box.cpu())
            if j%150==0:print(k,32*j,round(time.time()-start),flush=True)
        t=torch.cat(boxes)
        assert len(t)==len(ds) and torch.isfinite(t).all()
        save(cache/f'avg_{k}.pt',t)
    for part in (0,1,2):
        result={}
        diff={}
        reg={}
        ix={}
        for k in VAL:
            ref=read_weights(base/f'select_{k}.pt')
            assert ref['cache']['row'].tolist()==c.idx[k]
            old=ref['predictions']['edge84001']
            gt=ref['cache']['target']
            rgb=[c.rgb[int(r['image_id'])] for r in c.val[k]]
            sel=[i for i,g in enumerate(rgb) if part==2 or splitid(g)==part]
            ix[k]=[reg.setdefault(rgb[i],len(reg)) for i in sel]
            t=read_weights(cache/f'avg_{k}.pt')
            q=overlap(t[sel],gt[sel])
            b=overlap(old[sel],gt[sel])
            diff[k]=(q>=.5).int()-(b>=.5).int()
            result[k]=dict(n=len(q),acc50=100*float((q>=.5).double().mean()),acc75=100*float((q>=.75).double().mean()),
                           miou=100*float(q.double().mean()),gain=100*float(diff[k].double().mean()))
        m={key:mean(v[key] for v in result.values()) for key in ('acc50','acc75','miou','gain')}
        m['ci']=interval(diff,ix,len(reg),10000)
        print(part,m,flush=True)
        (HERE/f'average{part}.json').write_text(json.dumps(dict(macro=m,splits=result),indent=2))
if __name__=='__main__':run()
