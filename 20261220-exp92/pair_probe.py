"""Use held-out alternative statements to probe pairwise ranking, diagnostic only.
No fitting, no candidate recall claim. Ground truth is known in this oracle analysis.
"""
import os,json,collections,itertools
os.environ["CUDA_VISIBLE_DEVICES"]=""
from pathlib import Path
import numpy as np
import torch
torch.set_num_threads(2)
P=Path(__file__).resolve().parent
L=P.parent
C=L/'20261218-full91/completed'
read=lambda f:json.loads(f.read_bytes())
db=read(L/'20261218-full90/app/inputs/instances_nogoogle.json')
idx=read(L/'20261218-full90/app/checks/indices.json')
result={}
for k in read(P/'scores.json')['clean']['splits']:
 pack=torch.load(C/('select_'+k+'.pt'),map_location='cpu',weights_only=True)
 d=pack['cache']; t=d['target'].numpy()
 assert d['row'].tolist()==idx[k]
 rr=[db[k][j] for j in idx[k]]
 groups=collections.defaultdict(set); meaning=collections.defaultdict(set)
 known=collections.defaultdict(dict)
 for j,r in enumerate(rr):
  i=r['image_id']; label=(i,tuple(r['bbox']))
  text=' '.join(r['expressions'][0].lower().split())
  meaning[i,text].add(label)
  known[label].setdefault(text,j)
  groups[i,r['category_id']].add(label)
 single={key:[j for s,j in choices.items() if len(meaning[key[0],s])==1] for key,choices in known.items()}
 s=d['scores'].float().numpy()*float(d['scale'])
 xy=(np.arange(24)+.5)/24
 y,x=np.meshgrid(xy,xy,indexing='ij')
 pts=np.stack([x.ravel(),y.ravel()],-1)
 grid=((np.abs(pts[None]-t[:,None,:2])<=t[:,None,2:]/2).all(2))
 def iou(a,b):
  x,y,w,h=a;u,v,r,z=b
  area=max(0,min(x+w,u+r)-max(x,u))*max(0,min(y+h,v+z)-max(y,v))
  return area/(w*h+r*z-area)
 rows=[]
 for members in groups.values():
  for a,b in itertools.combinations(sorted(members),2):
   ia,ib=single[a],single[b]
   if min(len(ia),len(ib))<2 or iou(a[1],b[1])>=.1:continue
   mask1,mask2=grid[ia[0]],grid[ib[0]]
   m1,m2=mask1&~mask2,mask2&~mask1
   if not (m1.any() and m2.any()):continue
   f=s[ia+ib]
   diff=f[:,m1].max(1)-f[:,m2].max(1)
   A,B=diff[:len(ia)],diff[len(ia):]
   # Hide the current query and its counterpart. Compute reference on remaining statements only.
   thr=(((A.sum()-A)/(len(A)-1))[:,None]+((B.sum()-B)/(len(B)-1))[None,:])/2
   av=np.broadcast_to(A[:,None],thr.shape);bv=np.broadcast_to(B[None,:],thr.shape)
   pa,pb=av>0,bv<0
   qa,qb=av>thr,bv<thr
   pair=(av>bv)
   rows.append([((pa.mean()+pb.mean())/2),((qa.mean()+qb.mean())/2),pair.mean(),(pa&pb).mean(),(qa&qb).mean(),((~pa&qa).mean()+(~pb&qb).mean())/2,((pa&~qa).mean()+(pb&~qb).mean())/2])
 names='raw_single ref_single correct_order raw_both ref_both fixed broken'.split()
 result[k]={'pairs':len(rows),**dict(zip(names,(np.mean(rows,axis=0)*100).tolist()))}
print(result)
(P/'probe.json').write_text(json.dumps(result,indent=2))
