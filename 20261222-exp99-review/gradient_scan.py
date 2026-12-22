"""CPU only. Compare score gradients on the fixed 98 training scan. No updates."""
import argparse,sys,torch,json
from pathlib import Path
from torch.nn import functional as F
from mass_loss import rival_mass
D=Path(__file__).resolve().parent
r=D.parent
sys.path.insert(0,str(r/'20261221-exp96/app'))
from data95 import key,checked,load_image,mask56,raw_iou
from model96 import PooledGround
def inspect(logits,mask,wh):
    z=logits.detach().float().requires_grad_(True)
    a=mask.view(2,2,784)
    diff=(a-a.flip(0)).view(4,784)
    u=diff.clamp_min(0)
    v=(-diff).clamp_min(0)
    # Match 95-C: keep the group in the denominator of coverage, but an
    # undersized exclusive mask supplies no original pair-ranking gradient.
    clean=((u.sum(1)>.05)&(v.sum(1)>.05)).all()
    margin=((u/u.sum(1,True).clamp_min(1.e-6)-v/v.sum(1,True).clamp_min(1.e-6))*z).sum(1)
    old=F.softplus(1-margin).mean()*clean
    new=rival_mass(z,mask,wh,4)
    g,h=(torch.autograd.grad(l,z)[0] for l in [old,new])
    w=wh.float()
    size=(448*w/w.amax(1,keepdim=True)).round()
    start=(448-size)//2
    grid=torch.arange(28)*16+8
    valid=(grid>=start[:,:,None]) & (grid<(start+size)[:,:,None])
    keep=(valid[:,1,:,None]&valid[:,0,None,:]).reshape(4,784)
    mass=(z.masked_fill(~keep,-1.e4).softmax(1)*diff).sum(1)
    active=(g.norm(dim=1)>1.e-8)&(h.norm(dim=1)>1.e-8)
    cosine=F.cosine_similarity(g,h,dim=1,eps=1.e-12)
    assert torch.isfinite(cosine).all() and torch.isfinite(mass).all()
    ok=((u*keep).sum(1)>.05)&((v*keep).sum(1)>.05)
    return int((ok&(margin>=1)&(mass<0)).sum()),cosine[active].tolist(),int((ok&(mass<0)).sum())
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--assets',type=Path,required=True)
    p.add_argument('--images',type=Path,required=True)
    p.add_argument('--smoke',action='store_true')
    args=p.parse_args()
    torch.set_num_threads(3)
    rows=json.loads((r/'20261221-exp98/result/scan_rows.json').read_bytes())['rows']
    assert len(rows)==2048
    grouped={}
    for i,j,q,*_ in rows:grouped.setdefault(i,[]).append((j,q))
    assert len(grouped)==512 and all(len(v)==4 for v in grouped.values())
    if args.smoke:grouped={371536:grouped[371536]}
    paths={i:args.images/f'COCO_train2014_{i:012d}.jpg' for i in grouped}
    missing=sum(not x.exists() for x in paths.values())
    if missing:raise SystemExit(f'No run. Missing {missing} training images.')
    db=checked(r/'20261218-full90/app/inputs/instances_nogoogle.json')
    rgb=checked(r/'20261218-full90/app/checks/rgb.json')
    pilot=set(checked(r/'20261220-exp92/pilot.json')['rows']['pilot'])
    net=PooledGround(args.assets).eval()
    net.load_state_dict(torch.load(r/'20261221-exp96/result/P/model10.pt',map_location='cpu',weights_only=True))
    cos=[];hidden=lost=0
    for i,pairs in grouped.items():
        assert all(j in pilot for j,q in pairs)
        rec=[db['train'][j] for j,q in pairs]
        assert all(t['image_id']==i and t['category_id']==rec[0]['category_id'] for t in rec)
        assert key(rec[0])==key(rec[1]) and key(rec[2])==key(rec[3]) and raw_iou(rec[0]['bbox'],rec[2]['bbox'])<.1
        wh=torch.tensor([[t['width'],t['height']] for t in rec])
        image=load_image(paths[i],rec[0],rgb[str(i)])
        text=[t['expressions'][q].lower() for t,(_,q) in zip(rec,pairs)]
        masks=F.avg_pool2d(torch.stack([mask56(t) for t in rec])[:,None],2).flatten(1)
        with torch.no_grad():
            z=net(image.expand(4,-1,-1,-1),text,wh)[2]
        n,s,m=inspect(z,masks,wh)
        hidden+=n;cos+=s;lost+=m
    import statistics
    result=dict(smoke=args.smoke,images=len(grouped),phrases=len(grouped)*4,hidden=hidden,mass_lost=lost,active=len(cos),median_cos=statistics.median(cos) if cos else None,updates=0)
    print(result)
    # Only stream99 produces cache metadata required by audit_scan.
    (D/('grad_smoke.json' if args.smoke else 'grad_standalone.json')).write_text(json.dumps(result,indent=2)+'\n')
if __name__=='__main__':main()
