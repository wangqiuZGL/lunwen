"""Read only public InstanceVG annotation JSON. No training or model loading."""
import argparse, json, math, hashlib, random
from collections import Counter
from pathlib import Path
from itertools import combinations
import numpy as np
from pycocotools import mask as coco

SHA='b5760bc94c56840929129a3273f84638915c79f062ad242b47a64b87cc95f9a7'
DOMAINS=('refcoco_unc','refcocoplus_unc','refcocog_umd')
VAL=tuple('val_'+k for k in DOMAINS)
TEST=tuple(t+'_'+k for k in DOMAINS[:2] for t in ('testA','testB'))+('test_refcocog_umd',)
SPLITS=('train',)+VAL+TEST
def require(cond,msg):
    if not cond:raise ValueError(msg)

def digest(b):return hashlib.sha256(b).hexdigest()
def name(i):return 'COCO_train2014_%012d.jpg'%i
def read(path):
    data=Path(path).read_bytes()
    require(digest(data)==SHA,'unverified official JSON')
    return json.loads(data)

def rle(r):
    h,w=r['height'],r['width']
    m=r['mask']
    require(bool(m),'missing mask')
    if isinstance(m,list):return coco.merge(coco.frPyObjects(m,h,w))
    require(m['size']==[h,w],'RLE dimensions')
    return coco.frPyObjects(m,h,w) if isinstance(m['counts'],list) else m

def pixel_groups(folder,sizes):
    from PIL import Image
    groups={}
    for i,wh in sorted(sizes.items()):
        with Image.open(Path(folder)/name(i)) as im:
            require(im.size==wh,'incorrect image dimensions '+str(i))
            groups[i]=digest(str(wh).encode()+im.convert('RGB').tobytes())
    return groups

def ids(rows):return {r['image_id'] for r in rows}

def audit(db,folder=None,inspect_masks=True):
    require(set(SPLITS)<=set(db),'missing split '+str(set(SPLITS)-set(db)))
    sizes={}; counts={}; invalid=set()
    for key in SPLITS:
        rows=db[key]
        require(len(rows)>0,'empty '+key)
        phrases=0; bad=Counter(); objects=set(); queries=set()
        for j,r in enumerate(rows):
            i=r['image_id']; w,h=r['width'],r['height']
            require(all(type(v)==int and v>0 for v in [i,w,h]),'image metadata')
            require(sizes.setdefault(i,(w,h))==(w,h),'conflicting dimensions '+str(i))
            x,y,bw,bh=r['bbox']
            require(all(math.isfinite(v) for v in [x,y,bw,bh]) and min(w-x,h-y,x+bw,y+bh,bw,bh)>0,'bad box %s %d'%(key,j))
            if min(int(bw),int(bh))<1:bad['subpixel_box']+=1
            obj=(i,tuple(r['bbox']));objects.add(obj)
            expr=r['expressions']
            require(isinstance(expr,list) and len(expr)>0 and all(isinstance(s,str) and s.strip() for s in expr),'empty phrase %s %d'%(key,j))
            phrases+=len(expr)
            queries.update((obj,' '.join(s.lower().split())) for s in expr)
            if inspect_masks and key=='train':
                try:
                    if not int(coco.area(rle(r))):raise ValueError('empty mask')
                except Exception:
                    invalid.add(j);bad['invalid_mask']+=1
        counts[key]=dict(rows=len(rows),images=len(ids(rows)),phrases=phrases,unique_image_boxes=len(objects),
                         repeated_box_phrases=phrases-len(queries),issues=dict(bad))
    extra=set(db)-set(SPLITS)
    require(not extra,'unreviewed extra splits '+str(extra))
    token=pixel_groups(folder,sizes) if folder else {i:i for i in sizes}
    keys={k:{token[i] for i in ids(db[k])} for k in SPLITS}
    pairs={a+' / '+b:len(keys[a]&keys[b]) for a,b in combinations(SPLITS,2)}
    test=set.union(*(keys[k] for k in TEST))
    heldout=test.union(*(keys[k] for k in VAL))
    def keep(k,blocked):
        return [j for j,r in enumerate(db[k]) if token[r['image_id']] not in blocked and (k!='train' or j not in invalid)]
    plan={'train':keep('train',heldout)}
    plan.update({k:keep(k,test) for k in VAL})
    plan.update({k:keep(k,set()) for k in TEST})
    clean={k:{token[db[k][j]['image_id']] for j in plan[k]} for k in SPLITS}
    require(all(plan.values()) and not clean['train'] & heldout and not any(clean[k]&test for k in VAL),'split isolation')
    stats={k:dict(rows=len(v),images=len({db[k][j]['image_id'] for j in v}),
                  phrases=sum(len(db[k][j]['expressions']) for j in v)) for k,v in plan.items()}
    report=dict(source=SHA,raw=counts,pair_overlap=pairs,filtered=stats,
                train_excluded_images=len(ids(db['train']))-stats['train']['images'],
                invalid_mask_indices=sorted(invalid),mask_audit=inspect_masks,
                unique_image_ids=len(sizes),pixel_check=bool(folder),pixel_duplicate_ids=len(sizes)-len(set(token.values())) if folder else None,
                plan_sha=digest(json.dumps(plan,sort_keys=True).encode()),
                images_sha=digest(json.dumps(token,sort_keys=True).encode()) if folder else None)
    return plan,report

def subset(rows,indices,percent,seed):
    require(0<percent<=100,'sample percent')
    images=sorted({rows[j]['image_id'] for j in indices})
    random.Random(seed).shuffle(images)
    chosen=set(images[:max(1,len(images)*percent//100)])
    return [j for j in indices if rows[j]['image_id'] in chosen]

def pairs_for(db,key,indices,epoch=None,seed=0):
    if epoch is not None:
        require(key=='train','random expression sampling only allowed in train')
        rng=random.Random(seed+epoch*1000003)
        pairs=[(j,rng.randrange(len(db[key][j]['expressions']))) for j in indices]
        rng.shuffle(pairs)
        return pairs
    return [(j,q) for j in indices for q in range(len(db[key][j]['expressions']))]

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('annotations',type=Path)
    p.add_argument('--images',type=Path)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    plan,report=audit(read(a.annotations),a.images)
    a.output.mkdir(exist_ok=False,parents=True)
    (a.output/'indices.json').write_text(json.dumps(plan,sort_keys=True))
    (a.output/'audit.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))

