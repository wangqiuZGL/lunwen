"""Offline diagnostic, clean validation only. No access to held-out test predictions or GPU."""
import os,sys,collections,json,hashlib
os.environ["CUDA_VISIBLE_DEVICES"]=""
from pathlib import Path
import torch
import numpy as np
torch.set_num_threads(2)
P=Path(__file__).resolve().parent
L=P.parent
C=L/'20261218-full91/completed'
sys.path.insert(0,str(C.parent/'app'))
from readout82 import iou
read=lambda f:json.loads(f.read_bytes())
ss=read(P/'scores.json')['clean']
db=read(L/'20261218-full90/app/inputs/instances_nogoogle.json')
idx=read(L/'20261218-full90/app/checks/indices.json')
res={}
for k in ss['splits']:
 pack=torch.load(C/('select_'+k+'.pt'),map_location='cpu',weights_only=True)
 d=pack['cache'];p=d['pred'];t=d['target']
 assert d['row'].tolist()==idx[k]
 rr=[db[k][j] for j in idx[k]]
 groups=collections.defaultdict(list)
 for j,r in enumerate(rr):groups[r['image_id']].append(j)
 a,b=map(torch.cat,zip(*[(u.repeat_interleave(len(u)),u.repeat(len(u))) for u in map(torch.tensor,groups.values())]))
 g=iou(t[a],t[b]);z=iou(p,t)

 def codes(values):
  m={};return torch.tensor([m.setdefault(v,len(m)) for v in values])
 box=codes([tuple(r['bbox']) for r in rr])
 cat=codes([r['category_id'] for r in rr])
 text=codes([' '.join(r['expressions'][0].lower().split()) for r in rr])
 area=torch.tensor([r['bbox'][2]*r['bbox'][3]/r['width']/r['height'] for r in rr])
 length=torch.tensor([len(r['expressions'][0].split()) for r in rr])
 def anymask(cond):
  m=torch.zeros(len(p),dtype=torch.bool);m[a[cond]]=True;return m
 wrong=anymask((z[a]<.5)&(g<.1)&(iou(p[a],t[b])>=.5))
 assert wrong.sum()==ss['errors'][k]['groups'][0][0]
 alt=(box[a]==box[b])&(text[a]!=text[b])
 wrongtext=anymask(alt&(z[b]>=.5))&wrong
 assert wrongtext.sum()==ss['errors'][k]['groups'][0][3]
 # Fixed coarse partitions. Break ties in overlap attribution by prioritizing wrong-object.
 parts={'wrong':wrong,'border':(z<.5)&~wrong&(z>=.3),'far':(z<.3)&~wrong,'damaged':z>=.5}
 def row(mask):return [int(mask.sum()),int(((z<.5)&mask).sum())]
 stats={'area_lt10':row(area<.1),'area_rest':row(area>=.1),'length_1_6':row(length<=6),'length_7_12':row((length>6)&(length<=12)),'length_13plus':row(length>12)}
 runs=[]
 for seed in [84001,84002,84003]:
  q=pack['predictions']['edge'+str(seed)]
  ok=iou(q,t)>=.5
  cross=anymask(alt&ok[b])
  competing=(g<.1)&(cat[a]==cat[b])
  # A human-labeled same-category competitor is present and the other expression, aimed
  # at that competitor, is also predicted as it. Not necessarily a true object ID.
  onto=(iou(q[a],t[b])>=.5)&competing
  collapse=anymask(onto&ok[b]&(text[a]!=text[b]))
  rates={'edge':ok,'same_other':anymask(onto),'alt_success':cross,'same_other_alt':anymask(onto)&cross,'collapsed':collapse,'collapsed_alt':collapse&cross,**parts,**{'alt_'+key:m&cross for key,m in parts.items()}}
  runs.append({'accuracy':float(ok.double().mean()*100),**{key:float((m&~ok).double().mean()*100) for key,m in rates.items() if key!='edge'}})
 av={a:float(np.mean([r[a] for r in runs])) for a in runs[0]}
 assert abs(av['accuracy']-ss['splits'][k][-1])<1e-6
 assert abs(av['accuracy']+sum(av[x] for x in parts)-100)<1e-6
 res[k]=dict(n=len(rr),stats=stats,pp=av)
out={'splits':res,'macro':{x:float(np.mean([r['pp'][x] for r in res.values()])) for x in av}}
(P/'budget.json').write_text(json.dumps(out,indent=2))
print(out['macro'])
