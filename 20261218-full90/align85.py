import json,torch,collections,sys
from pathlib import Path
sys.path.insert(0,'.')
from readout82 import iou
p=Path('../20261212-full-S/completed_actual/training/selected_val')
m=json.loads((p/'manifest.json').read_text())
d=torch.load('../20261215-full85/val.pt',map_location='cpu',weights_only=True)
k='val_refcocoplus_unc'
db=json.load(open('inputs/instances_nogoogle.json'))[k]
ids=json.load(open('deployment/checks/pixels/indices.json'))[k]
def key(i,b,t):return (i,tuple(b),' '.join(t.lower().split()))
idx=collections.defaultdict(list)
for j,r in enumerate(m):idx[key(int(r['image'][-16:-4]),r['raw_xywh'],r['phrase'])].append(j)
rows=[]
for j in ids:
 r=db[j];l=idx[key(r['image_id'],r['bbox'],r['expressions'][0])]
 if l:rows.append(l.pop())
assert len(rows)==len(ids)==9899
torch.set_num_threads(2)
def target(r):
 w,h=r['width'],r['height'];x,y,a,b=r['bbox'];s=384/max(w,h)
 u=torch.tensor([x,y,x+a,y+b],dtype=torch.float32)
 u[::2].clamp_(0,w);u[1::2].clamp_(0,h)
 u*=s
 u+=torch.tensor([round((384-round(z*s))/2-.1) for z in [w,h,w,h]])
 return torch.cat(((u[:2]+u[2:])/2,u[2:]-u[:2]))/384
t=torch.stack([target(db[j]) for j in ids])
def score(b):
 z=iou(b[rows],t)
 return [100*v.double().mean().item() for v in [z>=.5,z>=.75,z]]
print('coarse',score(d['pred']))
from train84 import prepare,Edge84,clip
v=torch.load('../20261215-full85/val.pt',map_location='cpu',weights_only=True)
v.update(d)
v['wh']=torch.tensor([[r['original_size'][k] for k in ('width','height')] for r in m])
with torch.no_grad():
 x,b,_,wh=prepare(v,'edge','cpu')
 out=[]
 for seed in [84001,84002,84003]:
  net=Edge84()
  net.load_state_dict(torch.load('../20261215-full85/results/edge_%d.pt'%seed,map_location='cpu',weights_only=True)['state'])
  pred=clip(net.eval()(x,b),wh.double()).float()
  print(seed,(iou(pred,d['target'])>=.5).double().mean().item()*100)
  out.append(score(pred))
 print('edge',torch.tensor(out,dtype=torch.float64).mean(0).tolist())

