from pathlib import Path
import torch,json,sys
from mass_loss import rival_mass,loss99
D=Path(__file__).resolve().parent
r=D.parent
sys.path.append(str(r.parent/'tmp/syntax-audit-deps'))
torch.set_num_threads(3)
sys.path.insert(0,str(r/'20261221-exp96/app'))
from data95 import checked,load_image,mask56,box448,raw_iou
from model96 import PooledGround,pooled_loss
wh=torch.full((4,2),448.)
label=torch.zeros((4,784))
label[:2,0]=1
label[2:,1]=1
x=torch.zeros((4,784),requires_grad=True)
with torch.no_grad():
    x[:2,1]=4
    x[2:,0]=4
def f(x,canvas=wh):return rival_mass(x,label,canvas,4)
g,=torch.autograd.grad(f(x),x)
assert (g[:2,0]<0).all() and (g[2:,1]<0).all()
assert (g[:2,1]>0).all() and (g[2:,0]>0).all()
assert (g[:,2:]==0).all() and torch.isfinite(g).all()
assert f(x-g)<f(x) and torch.allclose(f(x),f(x+13))
assert rival_mass(x,label,wh,0)==0 and rival_mass(x,torch.ones_like(label),wh,4)==0
assert torch.allclose(f(x),rival_mass(x.flip(0),label.flip(0),wh,4))
assert torch.isfinite(f(x*1000))
assert f(x)>4 and f(x-g)<f(x)
# Real training image from the original pre-scan. No optimizer, no model update.
import torch.nn.functional as F
assets=r.parent/'tmp/cpu97'
db=checked(r/'20261218-full90/app/inputs/instances_nogoogle.json')
rgb=checked(r/'20261218-full90/app/checks/rgb.json')
pilot=set(checked(r/'20261220-exp92/pilot.json')['rows']['pilot'])
rows=[p for p in json.loads((r/'20261221-exp98/result/scan_rows.json').read_bytes())['rows'] if p[0]==371536]
assert len(rows)==4 and all(t[1] in pilot for t in rows)
rec=[db['train'][t[1]] for t in rows]
assert all(x['image_id']==371536 and x['category_id']==rec[0]['category_id'] for x in rec)
assert raw_iou(rec[0]['bbox'],rec[2]['bbox'])<.1
im=load_image(assets/'COCO_train2014_000000371536.jpg',rec[0],rgb['371536'])
wh=torch.tensor([[v['width'],v['height']] for v in rec])
masks=F.avg_pool2d(torch.stack([mask56(v) for v in rec])[:,None],2).flatten(1)
text=[v['expressions'][t[2]].lower() for v,t in zip(rec,rows)]
net=PooledGround(assets).eval()
net.load_state_dict(torch.load(r/'20261221-exp96/result/P/model10.pt',map_location='cpu',weights_only=True),strict=True)
with torch.no_grad():
    features=net.encoder(im.expand(4,-1,-1,-1),text,wh)
# Check graph to calibration and spatial features, without backpropagating through frozen layers.
out=net.readout(*features,wh)
mass=rival_mass(out[2],masks,wh,4)
grads=torch.autograd.grad(mass,[net.log_scale,net.seg[-1].weight],retain_graph=True)
assert all(torch.isfinite(v).all() for v in grads)
from data95 import geometry
_,nw,nh,l,t=geometry(rec[0])
grid=torch.arange(28)*16
def frac(a,size):return ((grid+16).clamp(a,a+size)-grid.clamp(a,a+size))/16
valid=(frac(t,nh)[:,None]*frac(l,nw)[None,:]).flatten().expand(4,-1)
b=dict(mask=masks,wh=wh,count=4,gt=torch.stack([box448(v) for v in rec]),valid=valid)
base=pooled_loss(out,b,'P')[0]
new=loss99(out,b,'P')[0]
assert torch.isfinite(new) and torch.allclose(new,base+.125*mass)
assert torch.equal(pooled_loss(out,b,'A')[0],loss99(out,b,'A')[0])
status=dict(cpu=True,optimizer_steps=0,train_images=1,expressions=4,synthetic_wrong=float(f(x).detach()),synthetic_corrected_direction=float(f(x-g).detach()),real_mass=float(mass.detach()),grad_norms=[float(q.norm()) for q in grads],base=float(base.detach()),proposed=float(new.detach()))
print(status)
(D/'smoke.json').write_text(json.dumps(status,indent=2)+'\n')

