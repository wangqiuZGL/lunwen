"""Train-only feasibility check on first 512 unique paired training images. No optimizer.
Background is restricted to valid cells outside every annotated training box in this image.
Matched control removes equal softmax mass in the same radial bands, with a fractional last cell.
"""
from pathlib import Path
import sys,os,json,hashlib,collections,time
import torch
sys.path.insert(0,str(Path.cwd()))
from run97 import check,base,cfg,images,sha,Corpus,Samples,PooledGround
from train import loader,log,write
from data95 import box448
from geometry95 import overlap,xy
D=Path(__file__).resolve().parent

def match(weight,rival,avail,distance,random):
    # Precision matters for very small masses. Distances in units of the 448 px side.
    src=weight.double()*rival
    ctrl=torch.zeros_like(src)
    bands=(distance*6).floor().long().clamp(0,8)
    perm=random.argsort(1)
    for j in range(9):
        m=src.masked_fill(bands!=j,0).sum(1,keepdim=True)
        supply=weight.double().masked_fill(~avail|(bands!=j),0).gather(1,perm)
        need=(m-(supply.cumsum(1)-supply)).clamp_min(0)
        chosen=torch.minimum(need,supply)
        ctrl.scatter_add_(1,perm,chosen)
    mass=src.sum(1)
    residual=(ctrl.sum(1)-mass).abs()
    valid=(residual<=1e-6*mass.clamp_min(1e-12))&(mass>1e-7)&(mass<1-1e-7)
    assert not (ctrl[~avail]>0).any()
    return ctrl.float(),valid,mass.float()

def check_control():
    w=torch.tensor([[.3,.2,.35,.15],[.3,.2,.35,.15]])
    other=torch.tensor([[1.,0,0,0]]*2)
    avail=torch.tensor([[False,True,True,True]]*2)
    dist=torch.tensor([[.01,.02,.03,.04],[.01,.03,.4,.45]])
    control,ok,mass=match(w,other,avail,dist,torch.tensor([[0.,.1,.2,.3]]*2))
    assert ok.tolist()==[True,False]
    torch.testing.assert_close(control[0],torch.tensor([0.,.2,.1,0.]))
    assert abs(float(control[0].sum()-mass[0]))<1e-6

@torch.no_grad()
def run():
    start=time.monotonic()
    plan=check()
    c=Corpus(cfg)
    spec=c.schedule('pilot',epoch=0,seed=95001)
    assert hashlib.sha256(json.dumps(spec).encode()).hexdigest()==plan['schedules'][0]
    chosen=[];ids=set()
    for i in range(0,len(spec)-3,4):
        j,q,pair=spec[i]
        im=c.train[j]['image_id']
        if not pair or im in ids:continue
        group=spec[i:i+4]
        assert all(flag and c.train[row]['image_id']==im for row,query,flag in group)
        chosen+=group
        ids.add(im)
        if len(ids)==512:break
    assert len(chosen)==2048 and len(ids)==512
    assert not ids.intersection({row['image_id'] for split in c.val.values() for row in split})
    path=D/'model96.pt'
    assert sha(path)=='df88f5b2d2624030a5d9715895045b18ea7f4bc158a135515a719c8902bab4b7'
    net=PooledGround(base)
    net.load_state_dict(torch.load(path,map_location='cpu',weights_only=True),strict=True)
    grid=net.grid[0].clone()
    blocked=collections.defaultdict(lambda:torch.zeros(784,dtype=torch.bool))
    visited=set()
    for j in c.fit['pilot']:
        r=c.train[j]
        im=r['image_id']
        if im not in ids or (im,tuple(r['bbox'])) in visited:continue
        visited.add((im,tuple(r['bbox'])))
        sides=xy(box448(r))
        blocked[im]|=((grid+1/56>sides[:2])&(grid-1/56<sides[2:])).all(1)
    assert set(blocked)==ids
    net.cuda().eval()
    outputs=[]
    for i,b in enumerate(loader(Samples(c,images,spec=chosen),32)):
        image=b['image'].cuda()
        wh=b['wh'].cuda()
        with torch.autocast('cuda',torch.bfloat16):
            ls,words,pad=net.encoder(image,b['text'],wh)
            w,sc,z=net.weights_and_logits(ls,words,pad,wh)
        w=w.squeeze(-1)
        f=ls[-1].float()
        gt=b['gt'].cuda()
        m=b['mask'].cuda().view(-1,2,2,784)
        unique=(m-m.flip(1)).clamp(0,1)
        own=unique.reshape(-1,784)
        rival=unique.flip(1).reshape(-1,784)
        avail=torch.stack([~blocked[im] for im in b['id'].tolist()]).cuda()
        avail=avail&(w>0)&(own==0)&(rival==0)
        dist=(net.grid-gt[:,None,:2]).norm(dim=2)
        rnd=torch.stack([torch.rand(784,generator=torch.Generator().manual_seed(98000+im)) for im in b['id'].tolist()]).cuda()
        ctrl,ok,mass=match(w,rival,avail,dist,rnd)
        def predict(weight):
            weight=weight/weight.sum(1,keepdim=True).clamp_min(1e-8)
            return net.bbox_embed(net.visu_proj((f*weight.unsqueeze(-1)).sum(1))).sigmoid()
        orig=net.bbox_embed(net.visu_proj((w.unsqueeze(-1)*f).sum(1))).sigmoid()
        alt=predict(w*(1-rival))
        bg=predict((w-ctrl).clamp_min(0))
        old=overlap(orig,gt)
        eligible=(old<.5)&((own*(w>0)).sum(1)>.05)&((rival*(w>0)).sum(1)>.05)&(mass<1-1e-7)
        matched=eligible&ok
        g,ga,gc=[overlap(x,gt,giou=True) for x in (orig,alt,bg)]
        q=(ga-g).clamp(0,1)
        benefit=(ga-torch.maximum(g,gc)).clamp(0,1)
        aa,bb=[overlap(x,gt) for x in (alt,bg)]
        vals=torch.stack([old,aa,bb,eligible,ok,matched,q,benefit,mass],1).cpu().tolist()
        for j,row in enumerate(vals):
            outputs.append([int(b['id'][j]),int(b['row'][j]),int(b['query'][j])]+row)
        if i%16==0:log('train-only scan',i+1,len(outputs),round(time.monotonic()-start,1))
    assert len(outputs)==2048
    names=['image','row','query','old','alt','bg','eligible','matchable','matched','q','benefit','mass']
    def select(flag):return [r for r in outputs if flag(dict(zip(names,r)))]
    active=select(lambda d:d['matched'] and d['benefit']>1e-6)
    info=dict(checkpoint='96-P epoch 10',optimizer_steps=0,n=len(outputs),images=len(ids),mistakes=len(select(lambda d:d['old']<.5)),
         eligible=len(select(lambda d:d['eligible'])),matched=len(select(lambda d:d['matched'])),q_positive=len(select(lambda d:d['eligible'] and d['q']>1e-6)),
         active=len(active),active_images=len({row[0] for row in active}),active_fraction=len(active)/len(outputs),
         matched_01=len(select(lambda d:d['matched'] and d['benefit']>=.01)),
         rescue_alt=len(select(lambda d:d['matched'] and d['alt']>=.5)),rescue_bg=len(select(lambda d:d['matched'] and d['bg']>=.5)),
         matchable_all=len(select(lambda d:d['matchable'])),seconds=time.monotonic()-start)
    info['passes']=info['active_fraction']>=.05 and info['active_images']>=50
    log('RESULT scan',info)
    write(dict(names=names,rows=outputs),D/'scan_rows.json')
    write(info,D/'scan98.json')

if __name__=='__main__':
    check_control()
    if sys.argv[1:]==['--test']:print('control test passed')
    elif sys.argv[1:]==['--scan-only'] and __debug__:
        torch.backends.cuda.matmul.allow_tf32=True
        torch.set_num_threads(2)
        run()
    else:raise SystemExit('explicit --scan-only or --test required')
