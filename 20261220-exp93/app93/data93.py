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


def raw_iou(a,b):
    x,y,w,h=a
    u,v,r,s=b
    area=max(0,min(x+w,u+r)-max(x,u))*max(0,min(y+h,v+s)-max(y,v))
    return area/(w*h+r*s-area)


class Corpus:
    def __init__(self, a):
        db=checked(a.assets/'inputs/instances_nogoogle.json')
        self.idx=checked(a.assets/'checks/indices.json')
        self.rgb={int(i):v for i,v in checked(a.assets/'checks/rgb.json').items()}
        spec=checked(a.indices/'pilot.json')
        pairs=checked(a.indices/'train_pairs.json')['pairs']
        self.train=db['train']
        self.val={k:[db[k][j] for j in self.idx[k]] for k in VAL}
        self.fit={'pilot':spec['rows']['pilot'], 'full':self.idx['train']}
        parts=('pilot','extension','cal')
        rows=sum([spec['rows'][k] for k in parts],[])
        require(len(rows)==len(set(rows))==113701 and sorted(rows)==sorted(self.fit['full']),'train rows')
        require(len(self.fit['pilot'])==22710,'pilot size')
        blocks=[{self.train[j]['image_id'] for j in spec['rows'][k]} for k in parts]
        blocks.append({r['image_id'] for k in self.idx if k!='train' for r in db[k]})
        tests={self.rgb[r['image_id']] for k in self.idx if k.startswith('test') for r in db[k]}
        require(all(self.rgb[r['image_id']] not in tests for vs in self.val.values() for r in vs),'val/test')
        for groups in (blocks,[{self.rgb[i] for i in b} for b in blocks]):
            require(sum(map(len,groups))==len(set.union(*groups)),'partition overlap')
        texts=collections.defaultdict(dict)
        meanings=collections.defaultdict(set)
        signatures=collections.defaultdict(set)
        for j in rows:
            r=self.train[j]
            k=key(r)
            signatures[k].add((r['category_id'],json.dumps(r['mask'],sort_keys=True)))
            for q,s in enumerate(r['expressions']):
                s=' '.join(s.lower().split())
                if s:
                    meanings[self.rgb[k[0]],s].add(k[1])
                    texts[k].setdefault(s,(j,q))
        self.alias={k:[x for s,x in t.items() if len(meanings[self.rgb[k[0]],s])==1]
                    for k,t in texts.items() if len(signatures[k])==1}
        self.links={stage:collections.defaultdict(list) for stage in self.fit}
        pilot=set(self.fit['pilot'])
        allowed=set(rows)
        for a1,b1 in pairs:
            require(all(j in allowed for j,q in a1+b1),'pair index')
            x,y=self.train[a1[0][0]],self.train[b1[0][0]]
            i=x['image_id']
            require(i==y['image_id'] and x['category_id']==y['category_id']
                    and raw_iou(x['bbox'],y['bbox'])<.1,'pair mismatch')
            edge=key(x),key(y)
            if min(len(self.alias.get(z,())) for z in edge)<2:
                continue
            self.links['full'][i].append(edge)
            if i in blocks[0]:
                require(all(j in pilot for k in edge for j,q in self.alias[k]),'pilot alias')
                self.links['pilot'][i].append(edge)
        for stage in self.links:
            self.links[stage]=dict(self.links[stage])
            require(len(self.links[stage])>=512,'few eligible images')

    def schedule(self,stage,epoch=0,seed=93001,scan=False):
        require(not scan or (stage=='pilot' and epoch==0 and seed==93001),'scan protocol')
        rng=random.Random(seed*100+epoch)
        links=self.links[stage]
        ids=sorted(links)
        rng.shuffle(ids)
        pool=self.fit[stage]
        ng=512 if scan else len(pool)//8
        groups=[]
        for h in range(ng):
            edge=rng.choice(links[ids[h%len(ids)]])
            groups.extend((j,q,True) for k in edge for j,q in rng.sample(self.alias[k],2))
        if scan:
            return groups
        by_image=collections.defaultdict(list)
        for j in pool:
            by_image[self.train[j]['image_id']].append(j)
        seen={self.train[j]['image_id'] for j,q,g in groups}
        chosen=[rng.choice(v) for i,v in by_image.items() if i not in seen]
        chosen_set=set(chosen)
        chosen.extend(rng.sample([j for j in pool if j not in chosen_set],
                                 len(pool)-len(groups)-len(chosen)))
        rng.shuffle(chosen)
        natural=[(j,rng.randrange(len(self.train[j]['expressions'])),False) for j in chosen]
        result=[]
        for i in range(0,len(pool),32):
            result.extend(groups[i//2:i//2+16])
            # Fill the final complete and partial batches after the last intact group.
            need=min(i+32,len(pool))-len(result)
            result.extend(natural[:need])
            del natural[:need]
        require(not natural and len(result)==len(pool),'batch accounting')
        require(len({self.train[j]['image_id'] for j,q,g in result})==len(by_image),'image coverage')
        return result


class Samples(torch.utils.data.Dataset):
    def __init__(self, corpus, images, spec=None, split=None):
        require((split in VAL and spec is None) or (split is None and spec is not None),'split')
        self.rgb=corpus.rgb
        self.root=Path(images)
        self.training=split is None
        self.rows=corpus.train if self.training else corpus.val[split]
        self.spec=spec if self.training else [(i,0,False) for i in range(len(self.rows))]
        self.indices=None if self.training else corpus.idx[split]

    def __len__(self):
        return len(self.spec)

    def __getitem__(self,i):
        j,q,paired=self.spec[i]
        r=self.rows[j]
        im=r['image_id']
        image=load_image(self.root/('COCO_train2014_%012d.jpg'%im),r,self.rgb[im])
        x=dict(image=image,text=r['expressions'][q].lower(),id=im,gt=box384(r),
               wh=torch.tensor([r['width'],r['height']]),paired=paired,
               row=j if self.training else self.indices[j],query=q)
        if self.training:
            _,w,h,l,t=geometry(r)
            grid=torch.arange(24)*16
            def frac(start,size):
                return ((grid+16).clamp(max=start+size)-grid.clamp(min=start)).clamp_min(0)/16
            valid=frac(t,h)[:,None]*frac(l,w)[None,:]
            mask=F.avg_pool2d(mask48(r)[None,None],2)[0,0]
            require(mask.sum()>0 and (mask<=valid+1e-5).all(),'bad coverage')
            x.update(mask=mask.flatten(),valid=valid.flatten())
        return x


def audit(c):
    report={}
    for name,n in [('pilot',22710),('full',113701)]:
        x=c.schedule(name)
        require(x==c.schedule(name) and x!=c.schedule(name,1),'seed or epoch')
        require(sum(t[2] for t in x)==4*(n//8),'incorrect group count')
        seen=set(c.fit[name])
        for i in range(0,n,32):
            batch=x[i:i+32]
            m=sum(t[2] for t in batch)
            require(m%4==0 and all(t[2] for t in batch[:m]),'group boundary')
            require(all(j in seen for j,q,g in batch),'escaped partition')
            for k in range(0,m,4):
                a,b,d,e=[key(c.train[j]) for j,q,_ in batch[k:k+4]]
                require(a==b and d==e and a!=d and a[0]==d[0],'pair alignment')
        cover=len({c.train[j]['image_id'] for j,q,g in x})
        require(cover==(4880 if name=='pilot' else 24407),'coverage')
        report[name]=dict(rows=len(x),steps=(n+31)//32,groups=n//8,images_covered=cover,
                          paired_images=len(c.links[name]),object_pairs=sum(map(len,c.links[name].values())),
                          sha256=hashlib.sha256(json.dumps(x).encode()).hexdigest())
    scan=c.schedule('pilot',scan=True)
    require(len(scan)==2048 and len({c.train[j]['image_id'] for j,q,_ in scan})==512,'scan')
    return report

