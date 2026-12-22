"""Resume-safe CPU inference on the fixed 512 training groups. No model updates."""
from gradient_scan import D,r,torch,json,checked,key,load_image,mask56,raw_iou,F,PooledGround,inspect
from pathlib import Path
import time,os,hashlib,statistics
torch.set_num_threads(4)
torch.set_num_interop_threads(1)
images=r.parent/'tmp/scan99-images'
assets=r.parent/'tmp/cpu97'
weights=r/'20261221-exp96/result/P/model10.pt'
scan=r/'20261221-exp98/result/scan_rows.json'
fingerprint=hashlib.sha256(weights.read_bytes()+scan.read_bytes()+Path(__file__).read_bytes()).hexdigest()
cache=r.parent/'tmp'/('logits99-'+fingerprint[:12])
cache.mkdir(parents=True,exist_ok=True)
rows=json.loads(scan.read_bytes())['rows']
groups={}
for i,j,q,*_ in rows:groups.setdefault(i,[]).append((j,q))
assert len(groups)==512 and len(rows)==2048 and all(len(v)==4 for v in groups.values())
db=checked(r/'20261218-full90/app/inputs/instances_nogoogle.json')['train']
rgb=checked(r/'20261218-full90/app/checks/rgb.json')
pilot=set(checked(r/'20261220-exp92/pilot.json')['rows']['pilot'])
net=PooledGround(assets).eval()
net.load_state_dict(torch.load(weights,map_location='cpu',weights_only=True))
hidden=lost=0;cos=[];start=time.monotonic();count=0
ids=list(groups)
print('cache',cache.name,flush=True)
while ids:
    before=len(ids)
    for i in list(ids):
        path=images/f'COCO_train2014_{i:012d}.jpg'
        if not path.exists():continue
        pairs=groups[i]
        assert all(j in pilot for j,q in pairs)
        rec=[db[j] for j,q in pairs]
        assert all(t['image_id']==i and t['category_id']==rec[0]['category_id'] for t in rec)
        assert key(rec[0])==key(rec[1]) and key(rec[2])==key(rec[3]) and raw_iou(rec[0]['bbox'],rec[2]['bbox'])<.1
        wh=torch.tensor([[t['width'],t['height']] for t in rec])
        image=load_image(path,rec[0],rgb[str(i)])
        text=[t['expressions'][q].lower() for t,(_,q) in zip(rec,pairs)]
        target=cache/f'{i}.pt'
        if target.exists():
            item=torch.load(target,map_location='cpu',weights_only=True)
            assert item['id']==i and item['pairs']==pairs and item['sha']==fingerprint
            z=item['z'];masks=item['mask']
        else:
            masks=F.avg_pool2d(torch.stack([mask56(t) for t in rec])[:,None],2).flatten(1)
            with torch.no_grad():
                out=net(image.expand(4,-1,-1,-1),text,wh)
                z=out[2].float().clone()
            assert torch.isfinite(z).all()
            tmp=target.with_suffix('.partial')
            torch.save({'id':i,'sha':fingerprint,'pairs':pairs,'z':z,'mask':masks,'wh':wh,'coarse':out[0][0],'final':out[1]},tmp)
            tmp.replace(target)
        n,s,m=inspect(z,masks,wh)
        hidden+=n;cos+=s;lost+=m
        count+=1
        ids.remove(i)
        if count%16==0 or count in (1,4):
            print(count,'images',round(time.monotonic()-start,1),'s',hidden,lost,flush=True)
    if len(ids)==before:break
if ids:raise SystemExit('Missing '+str(len(ids))+' images; resume with the same script.')
res=dict(smoke=False,images=count,phrases=count*4,hidden=hidden,mass_lost=lost,active=len(cos),median_cos=statistics.median(cos) if cos else None,updates=0,cache=cache.name,sha=fingerprint)
print(res)
(D/'grad_scan.json').write_text(json.dumps(res,indent=2)+'\n')
