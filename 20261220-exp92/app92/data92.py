"""Train-only pairing and deterministic 384 canvas. Validation never supplies rivals."""
import hashlib, json, random, collections
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from frozen91 import require,sha

def geometry(r):
    s=384/max(r['width'],r['height'])
    w,h=round(r['width']*s),round(r['height']*s)
    return s,w,h,(384-w)//2,(384-h)//2

def load_image(path,r,digest):
    with Image.open(path) as f:
        im=f.convert('RGB')
    require(im.size==(r['width'],r['height']),'image size')
    require(hashlib.sha256(str(im.size).encode()+im.tobytes()).hexdigest()==digest,'RGB mismatch '+str(path))
    _,w,h,l,t=geometry(r)
    u=torch.from_numpy(np.asarray(im.resize((w,h),Image.Resampling.BILINEAR)).copy()).float()/255.
    z=(u-torch.tensor([.485,.456,.406]))/torch.tensor([.229,.224,.225])
    return F.pad(z.permute(2,0,1),(l,384-w-l,t,384-h-t))

def box384(r):
    s,_,_,l,t=geometry(r)
    x,y,w,h=r['bbox']
    v=torch.tensor([x,y,x+w,y+h],dtype=torch.float32)
    v[::2].clamp_(0,r['width'])
    v[1::2].clamp_(0,r['height'])
    v=v*s+torch.tensor([l,t,l,t])
    return torch.cat(((v[:2]+v[2:])/2,v[2:]-v[:2]))/384


VAL=('val_refcoco_unc','val_refcocoplus_unc','val_refcocog_umd')
PIN={'indices.json':'6cd53ca3471033f7ebc0ba603674124217d621b35dd7e8878a9987ddff83ba19',
     'rgb.json':'1ca0c792d50b8ef12c054de197f4c8a9c5eca7774370a33951849e55170266ab',
     'pilot.json':'b87dcd41df316fe25bfd613822abc0496757a375f5f100a233b2c30e60d11e5f',
     'train_pairs.json':'9182a3b24a0879e91756fca9289b0f23b26150887c28d614c151000accc2b65f',
     'instances_nogoogle.json':'b5760bc94c56840929129a3273f84638915c79f062ad242b47a64b87cc95f9a7'}

def checked(p):
    require(sha(p)==PIN[p.name],'wrong data '+str(p))
    return json.loads(p.read_bytes())

def mask48(r,rect=False):
    from pycocotools import mask as coco
    h,w=r['height'],r['width']
    if rect:
        m=torch.zeros(h,w)
        x,y,b,c=r['bbox']
        m[max(0,round(y)):round(y+c),max(0,round(x)):round(x+b)]=1
    else:
        v=r['mask']
        if isinstance(v,list):
            v=coco.merge(coco.frPyObjects(v,h,w))
        elif isinstance(v['counts'],list):
            v=coco.frPyObjects(v,h,w)
        m=torch.from_numpy(coco.decode(v).copy()).float()
    require(m.shape==(h,w) and m.any(),'invalid mask')
    _,nw,nh,l,t=geometry(r)
    m=F.interpolate(m[None,None],size=(nh,nw),mode='area')
    return F.avg_pool2d(F.pad(m,(l,384-nw-l,t,384-nh-t)),8)[0,0]

def key(r):
    return (r['image_id'],tuple(r['bbox']))

class Plan:
    def __init__(self,assets,indices,full=False):
        assets,indices=Path(assets),Path(indices)
        db=checked(assets/'inputs/instances_nogoogle.json')
        idx=checked(assets/'checks/indices.json')
        self.rgb={int(i):v for i,v in checked(assets/'checks/rgb.json').items()}
        spec=checked(indices/'pilot.json')
        pairs=checked(indices/'train_pairs.json')['pairs']
        self.full=full
        self.rows=db['train']
        self.val={k:[db[k][j] for j in idx[k]] for k in VAL}
        tr=spec['rows']
        self.fit=tr['pilot']+(tr['extension'] if full else [])
        self.cal=tr['cal']
        rgb=lambda r:self.rgb[r['image_id']]
        held={rgb(r) for k in idx if k!='train' for r in db[k]}
        test={rgb(r) for k in idx if k.startswith('test') for r in db[k]}
        sets=[{rgb(self.rows[j]) for j in tr[k]} for k in ('pilot','extension','cal')]+[held]
        require(sum(map(len,sets))==len(set.union(*sets)),'cross-partition image')
        require(not test&{rgb(r) for group in self.val.values() for r in group},'val-test overlap')
        require(set(sum(tr.values(),[]))==set(idx['train']),'train plan')
        order=sorted(sets[2],key=lambda x:hashlib.sha256(('exp92-r1:'+x).encode()).hexdigest())
        self.temp=set(order[:610])
        self.objects=collections.defaultdict(dict)
        texts=collections.defaultdict(dict)
        meaning=collections.defaultdict(set)
        for j in self.fit:
            r=self.rows[j]
            k=key(r)
            self.objects[k[0]].setdefault(k,j)
            for q,s in enumerate(r['expressions']):
                s=' '.join(s.lower().split())
                texts[k].setdefault(s,(j,q))
                meaning[k[0],s].add(k)
        self.alias={k:[v for s,v in t.items() if len(meaning[k[0],s])==1] for k,t in texts.items()}
        self.links=collections.defaultdict(list)
        allowed=set(self.fit)
        for part in (['pilot','extension'] if full else ['pilot']):
            for i in spec['pair_ids'][part]:
                a,b=pairs[i]
                require(all(j in allowed for j,q in a+b),'invalid pair index')
                x,y=[self.rows[z[0][0]] for z in (a,b)]
                require(x['image_id']==y['image_id'] and x['category_id']==y['category_id'] and
                        min(len(self.alias[key(r)]) for r in (x,y))>=2,'invalid pair')
                self.links[x['image_id']].append((key(x),key(y)))
        self.images=sorted(self.links)
        self.groups=(len(self.fit)//8)
        require(len(self.fit)==(107891 if full else 22710),'size')

    def schedule(self,epoch):
        # Groups form a contiguous multiple of four. Every microbatch begins on a group boundary.
        rng=random.Random(92001+epoch)
        ids=list(self.images)
        rng.shuffle(ids)
        out=[]
        for h in range(self.groups):
            i=ids[h%len(ids)]
            a,b=rng.choice(self.links[i])
            for target,rival in [(a,b),(b,a)]:
                for j,q in rng.sample(self.alias[target],2):
                    out.append((j,q,self.objects[i][rival]))
        for j in rng.sample(self.fit,len(self.fit)-len(out)):
            out.append((j,rng.randrange(len(self.rows[j]['expressions'])),-1))
        return out

    def natural(self,part):
        require(part in ('natural','temp','threshold'),'bad natural partition')
        pool=self.fit if part=='natural' else self.cal
        rng=random.Random(92011)
        return [(j,rng.randrange(len(self.rows[j]['expressions'])),-1) for j in pool
                if part=='natural' or (self.rgb[self.rows[j]['image_id']] in self.temp)==(part=='temp')]

    def targets(self,j,rival):
        r=self.rows[j]
        d=self.objects[r['image_id']]
        chosen=[key(r)]
        if rival>=0:
            chosen.append(key(self.rows[rival]))
        order=sorted(d,key=lambda k:(self.rows[d[k]]['category_id']!=r['category_id'],k))
        return [self.rows[d[k]] for k in (chosen+[k for k in order if k not in chosen])[:8]]

class Samples(torch.utils.data.Dataset):
    def __init__(self,plan,root,part,epoch=0,rect=False):
        self.plan,self.root,self.part,self.rect=plan,Path(root),part,rect
        if part in VAL:
            self.rows=plan.val[part]
            self.spec=[(i,0,-1) for i in range(len(self.rows))]
        else:
            self.rows=plan.rows
            self.spec=plan.schedule(epoch) if part=='paired' else plan.natural(part)
    def __len__(self):
        return len(self.spec)
    def __getitem__(self,index):
        j,q,rival=self.spec[index]
        r=self.rows[j]
        i=r['image_id']
        photo=load_image(self.root/('COCO_train2014_%012d.jpg'%i),r,self.plan.rgb[i])
        row=dict(image=photo,text=r['expressions'][q].lower(),wh=torch.tensor([r['width'],r['height']]),
                 gt=box384(r),id=i,row=j,query=q,paired=rival>=0)
        if self.part=='paired':
            rr=self.plan.targets(j,rival)
            n=len(rr)
            row.update(count=n,boxes=F.pad(torch.stack([box384(x) for x in rr]),(0,0,0,8-n)),
                       masks=F.pad(torch.stack([mask48(x,self.rect) for x in rr]),(0,0,0,0,0,8-n)))
        return row

