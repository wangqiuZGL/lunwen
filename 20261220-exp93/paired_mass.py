"""Validation-only diagnostic for experiment 91. Compute target/distractor share of actual pooling mass."""
from pathlib import Path
import sys,json,os
os.environ['CUDA_VISIBLE_DEVICES']=''
P=Path(__file__).resolve().parent
L=P.parent
E=L/'20261220-exp92'
sys.path.insert(0,str(E/'app92'))
from data92 import checked,VAL,geometry
from frozen91 import read_weights
from proposal92 import overlap
from pycocotools import mask as coco
import numpy as np,torch,collections
torch.set_num_threads(2)
db=checked(L/'20261218-full90/app/inputs/instances_nogoogle.json')
idx=checked(L/'20261218-full90/app/checks/indices.json')
def mask(r):
 h,w=r['height'],r['width']; v=r['mask']
 if isinstance(v,list):v=coco.merge(coco.frPyObjects(v,h,w))
 elif isinstance(v['counts'],list):v=coco.frPyObjects(v,h,w)
 x=coco.decode(v).astype('float32')
 _,nw,nh,l,t=geometry(r)
 m=np.zeros((384,384),dtype=np.float32)
 m[t:t+nh,l:l+nw]=torch.nn.functional.interpolate(torch.from_numpy(x)[None,None],(nh,nw),mode='area')[0,0].numpy()
 return m
def grid(m):
 return m.reshape(24,16,24,16).mean((1,3)).ravel()
out={}
for k in VAL:
 v=read_weights(L/('20261218-full91/completed/select_'+k+'.pt'))
 d=v['cache']; assert d['row'].tolist()==idx[k]
 t=d['target'];p=d['pred']
 a=overlap(p,t)
 probs=(d['scores'].float()*d['scale']).softmax(-1).numpy()
 rows=[db[k][j] for j in idx[k]]
 group=collections.defaultdict(list)
 for j,r in enumerate(rows):group[r['image_id']].append(j)
 text=lambda j:' '.join(rows[j]['expressions'][0].lower().split())
 result=[]
 for ii in group.values():
    failed=[j for j in ii if a[j]<.5]
    if not failed:continue
    masks={}
    def region(j):
        b=tuple(rows[j]['bbox'])
        if b not in masks:masks[b]=mask(rows[j])
        return masks[b]
    for j in failed:
        cand=overlap(p[j],t[ii]).masked_fill(overlap(t[j],t[ii])>=.1,-1)
        cand[torch.tensor([rows[j]['category_id']!=rows[q]['category_id'] for q in ii])]=-1
        b=ii[int(cand.argmax())]
        if cand.max()<.5:continue
        aa=region(j);bb=region(b)
        m=grid(np.maximum(aa-bb,0));n=grid(np.maximum(bb-aa,0))
        ab=probs[ii]@np.stack([m,n]).T
        share=ab[:,0]/np.maximum(ab.sum(1),1e-12)
        choices={}
        for z,q in enumerate(ii):
            if text(q)!=text(j) and rows[j]['bbox']==rows[q]['bbox']:choices.setdefault(text(q),z)
        others=list(choices.values())
        alt=[z for z,q in enumerate(ii) if text(q)!=text(j) and rows[j]['bbox']==rows[q]['bbox'] and a[q]>=.5]
        pos=ii.index(j)
        result.append(dict(image=rows[j]['image_id'],row=idx[k][j],target_mass=float(ab[pos,0]),
               rival_mass=float(ab[pos,1]),share=float(share[pos]),area_target=float(m.sum()),area_rival=float(n.sum()),
               alternatives=[[float(share[q]),bool(a[ii[q]]>=.5),float(ab[q].sum())] for q in others],
               alt_count=len(alt),alt_median=float(np.median(share[alt])) if alt else None))
 out[k]=result
 print(k,len(result),flush=True)
(P/'paired_mass.json').write_text(json.dumps(out,separators=(',',':')))
