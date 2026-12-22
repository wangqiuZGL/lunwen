"""Select fixed diagnostic rows, then fetch only missing public COCO images."""
from pathlib import Path
import hashlib,io,json,random,urllib.request,time
from concurrent.futures import ThreadPoolExecutor,as_completed
from PIL import Image
import torch
D=Path(__file__).resolve().parent
root=D.parent
source=root/'20261218-full91/completed'
cache=root.parent/'tmp'/'exp101'
splits=['val_refcoco_unc','val_refcocoplus_unc','val_refcocog_umd']
def sha(raw):return hashlib.sha256(raw).hexdigest()
def rgb(im):return sha(str(im.size).encode()+im.tobytes())
def load(p):return torch.load(p,map_location='cpu',weights_only=True)
def overlap(a,b):
    lo1,hi1=a[:,:2]-a[:,2:]*.5,a[:,:2]+a[:,2:]*.5
    lo2,hi2=b[:,:2]-b[:,2:]*.5,b[:,:2]+b[:,2:]*.5
    cross=(torch.minimum(hi1,hi2)-torch.maximum(lo1,lo2)).clamp_min(0).prod(-1)
    return cross/((hi1-lo1).prod(-1)+(hi2-lo2).prod(-1)-cross).clamp_min(1e-12)
def plan():
    assets=root/'20261218-full90/app'
    path=assets/'inputs/instances_nogoogle.json'
    data=path.read_bytes()
    assert sha(data)=='b5760bc94c56840929129a3273f84638915c79f062ad242b47a64b87cc95f9a7'
    db=json.loads(data);del data
    idx=json.loads((assets/'checks/indices.json').read_bytes())
    hashes=json.loads((assets/'checks/rgb.json').read_bytes())
    excluded={hashes[str(db[s][i]['image_id'])] for s in idx if s.startswith('test') or s=='train' for i in idx[s]}
    rng=random.Random(101001)
    chosen=[];sizes={}
    for k in splits:
        h=load(source/('select_'+k+'.pt'))
        x=h['cache']
        assert x['row'].tolist()==idx[k]
        hit=overlap(h['predictions']['edge84001'],x['target'])>=.5
        sizes[k]=[len(hit),int(hit.sum())]
        for flag,size in [(False,80),(True,40)]:
            for j in rng.sample(torch.where(hit==flag)[0].tolist(),size):
                row=idx[k][j]
                rec=db[k][row]
                im=int(rec['image_id'])
                digest=hashes[str(im)]
                assert digest not in excluded
                assert x['wh'][j].tolist()==[rec['width'],rec['height']]
                chosen.append(dict(split=k,position=j,row=row,image=im,digest=digest,
                                   text=rec['expressions'][int(x['query'][j])].lower(),flag=flag))
    return dict(rows=chosen,sizes=sizes)
def fetch(a):
    i=a['image']
    p=cache/f'{i:012d}.jpg'
    if p.exists():
        with Image.open(p) as im:assert rgb(im.convert('RGB'))==a['digest']
        return 0
    for turn in range(3):
        try:
            rel=(f'train2014/COCO_train2014_{i:012d}.jpg' if turn!=1 else f'train2017/{i:012d}.jpg')
            with urllib.request.urlopen('https://s3.amazonaws.com/images.cocodataset.org/'+rel,timeout=18) as req:
                raw=req.read(4000000)
                assert req.status==200 and len(raw)<4000000
            with Image.open(io.BytesIO(raw),formats=['JPEG']) as im:
                assert max(im.size)<=4096 and rgb(im.convert('RGB'))==a['digest']
            tmp=p.with_suffix('.part')
            tmp.write_bytes(raw);tmp.replace(p)
            return len(raw)
        except Exception:
            if turn==2:raise
            time.sleep(turn+1)
if __name__=='__main__':
    import sys
    torch.set_num_threads(1)
    cache.mkdir(exist_ok=True)
    p=plan()
    raw=json.dumps(p,sort_keys=True).encode()
    f=cache/'plan.json'
    if f.exists():assert raw==f.read_bytes()
    else:f.write_bytes(raw)
    print('row lock',sha(raw),p['sizes'])
    unique={a['image']:a for a in p['rows']}
    if '--check' in sys.argv:unique={a['image']:a for a in p['rows'][:4]}
    print('images',len(unique))
    failed=[];total=0
    with ThreadPoolExecutor(6) as pool:
        futures={pool.submit(fetch,a):a for a in unique.values()}
        for fut in as_completed(futures):
            try:total+=fut.result()
            except Exception as e:failed.append((futures[fut]['image'],str(e)[:40]))
    print('bytes',total,'failed',failed[:5])
    assert not failed
