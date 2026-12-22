"""CPU only. No training, no test-driven selection. Run with python audit92.py."""
from pathlib import Path
import json,sys,hashlib,collections,csv,os
os.environ['CUDA_VISIBLE_DEVICES']=''
import numpy as np
import torch

torch.set_num_threads(3)
P=Path(__file__).resolve().parent
L=P.parent
R=L/'20261218-full91'
C=R/'completed'
sys.path.insert(0,str(R/'app'))
from readout82 import iou,xy
from consensus82 import clip
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def read(f):return json.loads(f.read_bytes())
def write(f,x):(P/f).write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf8')
for line in (C/'checks_final.txt').read_text().splitlines():
 h,name=line.split()
 assert sha(C/Path(name).name)==h
meta=read(C/'identity.json')
ann=L/'20261218-full90/app/inputs/instances_nogoogle.json'
assert sha(ann)==meta['audit']['source']
db=read(ann)
plan=read(L/'20261218-full90/app/checks/indices.json')
assert hashlib.sha256(json.dumps(plan,sort_keys=True).encode()).hexdigest()==meta['audit']['plan_sha']
seeds=meta['heads']
keys='val_refcoco_unc testA_refcoco_unc testB_refcoco_unc val_refcocoplus_unc testA_refcocoplus_unc testB_refcocoplus_unc val_refcocog_umd test_refcocog_umd'.split()
official=read(C/'test.json')
val=read(C/'val.json')
literature={'OneRef-B':[91.89,94.31,88.58,86.38,90.38,79.47,86.82,87.32],'DeCo-B':[93.4,95.6,90.5,89.4,92.7,83.7,89.2,89.8]}
for name,seq in literature.items():print(name,np.mean(seq))
def check(k,select):
 pack=torch.load(C/(('select_' if select else 'official_')+k+'.pt'),weights_only=True,map_location='cpu')
 assert pack['id']==read(C/'lock.json')['id']
 d=pack['cache'];p=d['pred'];t=d['target'];pred=pack['predictions']
 expected=plan[k] if select else list(range(len(db[k])))
 assert expected==d['row'].tolist() and d['query'].eq(0).all()
 rr=[db[k][i] for i in expected]
 assert all(len(r['expressions'])==1 for r in rr)
 g={'coarse':p,**pred}
 hits={}
 for mode,b in g.items():
  z=iou(b,t)
  data=torch.stack([(z>=.5).double(),(z>=.75).double(),z.double()],1).numpy()*100
  hits[mode]=data
 for mode in ['geometry','edge']:hits[mode]=np.mean([hits[mode+str(s)] for s in seeds],axis=0)
 for mode,data in hits.items():
  a=(val if select else official)[k][mode]
  assert np.allclose(data.mean(0),[a[x] for x in ['acc50','acc75','miou']],atol=1e-6,rtol=0)
 return d,rr,hits
def oracle(d):
 # For fixed other sides IoU is monotone towards the target side up to that side,
 # with a possible zero-overlap plateau. Projection gives the best achievable IoU.
 p=d['pred']; t=d['target'];b=xy(p);gt=xy(t)
 delta=p[:,2:].repeat(1,2)*.25
 x=torch.max(b-delta,torch.min(b+delta,gt))
 y=torch.cat(((x[:,:2]+x[:,2:])/2,x[:,2:]-x[:,:2]),1)
 z=iou(clip(y,d['wh'].double()).float(),t)
 return torch.maximum(z,iou(p,t))
def diagnostics(k,d,rr,hits):
 t=d['target'];p=d['pred'];z=iou(p,t);fail=z<.5
 groups=collections.defaultdict(list);syn=collections.defaultdict(dict)
 def key(r):return (r['image_id'],tuple(r['bbox']))
 def text(r):return ' '.join(r['expressions'][0].lower().split())
 for i,r in enumerate(rr):
  groups[r['image_id']].append(i)
  syn[key(r)][text(r)]=bool(z[i]>=.5)
 other=torch.zeros_like(fail);same=other.clone()
 cat=torch.tensor([r['category_id'] for r in rr])
 for g in groups.values():
  u=torch.tensor(g);a=u.repeat_interleave(len(g));b=u.repeat(len(g))
  hit=(iou(p[a],t[b])>=.5)&(iou(t[a],t[b])<.1)&fail[a]
  other[a[hit]]=True
  same[a[hit&(cat[a]==cat[b])]]=True
 hasalt=torch.tensor([len(syn[key(r)])>1 for r in rr])
 rescued=torch.tensor([any(v for s,v in syn[key(r)].items() if s!=text(r)) for r in rr])
 allow=oracle(d)>=.5
 fixed=hits['edge'][:,0]/100
 assert not np.any((fixed>0)&~allow.numpy())
 def nums(m):
  return [int(m.sum()),int((m&allow).sum()),int((m&hasalt).sum()),int((m&rescued).sum()),round(float(fixed[m.numpy()].sum()),3)]
 a={'n':len(t),'groups':[nums(m) for m in [other,fail&~other&(z>=.3),fail&~other&(z<.3),fail]],'same_class':int(same.sum()),'regress':round(float((1-fixed)[~fail.numpy()].sum()),3),'upper':float(allow.double().mean()*100)}
 assert a['groups'][0][0]==read(C/'error_audit.json')[k]['other_object'][0]
 return a
def paired(data):
 ids=np.unique(np.concatenate([x[0] for x in data]))
 groups=np.zeros((len(ids),len(data),5))
 for j,(ii,v) in enumerate(data):
  idx=np.searchsorted(ids,ii)
  groups[:,j,0]=np.bincount(idx,minlength=len(ids))
  for i,(c,b) in enumerate([(0,'coarse'),(0,'geometry'),(1,'coarse'),(1,'geometry')]):
   groups[:,j,i+1]=np.bincount(idx,weights=v['edge'][:,c]-v[b][:,c],minlength=len(ids))
 observed=(groups.sum(0)[:,1:]/groups.sum(0)[:,:1]).mean(0)
 rng=np.random.default_rng(92001)
 dist=[]
 for _ in range(100):
  g=groups[rng.integers(0,len(ids),size=(50,len(ids)))].sum(1)
  dist.append((g[:,:,1:]/g[:,:,:1]).mean(1))
 dist=np.concatenate(dist,0)
 ci=np.percentile(dist,[2.5,97.5],axis=0)
 # paired image cluster wild sign randomization; no independent treatment assignment assumed
 cont=(groups[:,:,1:]/groups.sum(0)[None,:,:1]).mean(1)
 z=0
 for i in range(100):
  sim=(rng.choice([-1.,1.],size=(100,len(ids)))@cont)
  z=z+(np.abs(sim)>=np.abs(observed)-1e-12).sum(0)
 p=(1+z)/10001;ix=np.argsort(p)
 adj=np.zeros_like(p)
 adj[ix]=np.minimum(1,np.maximum.accumulate(p[ix]*np.arange(4,0,-1)))
 return dict(images=len(ids),rows=sum(len(x[0]) for x in data),delta=observed.tolist(),ci=ci.T.tolist(),p=p.tolist(),holm=adj.tolist())
results={}
for select in (True,False):
 data=[];errors={};ss=val if select else official
 for k in keys:
  if k not in ss:continue
  d,rr,h=check(k,select)
  data.append((np.array([r['image_id'] for r in rr]),h))
  if select:errors[k]=diagnostics(k,d,rr,h)
 stats=paired(data)
 stats['means']={m:np.mean([h[m].mean(0) for ii,h in data],axis=0).tolist() for m in data[0][1]}
 stats['splits']={k:[ss[k][m]['acc50'] for m in ['coarse','geometry','edge']] for k in keys if k in ss}
 if select:stats['errors']=errors
 results['clean' if select else 'official']=stats
 print(stats['delta'],stats['ci'],stats['holm'],stats['rows'],stats['images'])
 print(errors)
results['papers']=literature
write('scores.json',results)
with open(P/'eight_splits.csv','w',encoding='utf-8-sig',newline='') as f:
 w=csv.writer(f);w.writerow(['split','91 coarse','91 geometry','91 edge','OneRef-B','DeCo-B','91 minus OneRef','91 minus DeCo'])
 for j,k in enumerate(keys):
  r=results['official']['splits'][k];a,b=[x[j] for x in literature.values()]
  w.writerow([k,*r,a,b,r[2]-a,r[2]-b])
