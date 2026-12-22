import torch,numpy as np,sys,json,pathlib
sys.path.insert(0,'app')
from readout82 import iou
P=pathlib.Path
root=P('completed')
torch.set_num_threads(2)
db=json.loads(P('../20261218-full90/app/inputs/instances_nogoogle.json').read_bytes())
out={}
for k in json.loads((root/'val.json').read_bytes()):
 p=torch.load(root/('select_'+k+'.pt'),weights_only=True,map_location='cpu')
 d=p['cache'];pred=p['predictions']
 ids=np.array([db[k][j]['image_id'] for j in d['row'].tolist()])
 for m in ['edge','geometry','coarse']:
  boxes=[d['pred']] if m=='coarse' else [pred[m+str(i)] for i in (84001,84002,84003)]
  out[k,m]=torch.stack([iou(b,d['target']) for b in boxes]).numpy()
 out[k,'id']=ids
rng=np.random.default_rng(91)
keys=list(json.loads((root/'val.json').read_bytes()))
union=np.unique(np.concatenate([out[k,'id'] for k in keys]))
groups=np.zeros((len(union),3,5))
for j,k in enumerate(keys):
 idx=np.searchsorted(union,out[k,'id'])
 groups[:,j,0]=np.bincount(idx,minlength=len(union))
 for i,(cut,ref) in enumerate([(.5,'coarse'),(.5,'geometry'),(.75,'coarse'),(.75,'geometry')]):
  delta=(out[k,'edge']>=cut).mean(0)-(out[k,ref]>=cut).mean(0)
  groups[:,j,i+1]=np.bincount(idx,weights=delta,minlength=len(union))
y=[]
for i in range(100):
 a=groups[rng.integers(len(union),size=(50,len(union)))].sum(1)
 y.extend(100*(a[:,:,1:]/a[:,:,:1]).mean(1))
ci=np.percentile(y,[2.5,97.5],axis=0)
print(ci)
(root/'paired_ci.json').write_text(json.dumps(dict(order=['50_vs_coarse','50_vs_geometry','75_vs_coarse','75_vs_geometry'],n_images=len(union),CI95=ci.tolist()),indent=2))
