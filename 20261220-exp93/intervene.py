"""Oracle intervention, NOT deployable. No training, only historical local clean-val triplets."""
from pathlib import Path
import sys,os,json
os.environ['CUDA_VISIBLE_DEVICES']=''
P=Path(__file__).resolve().parent
L=P.parent
E=L/'20261220-exp92'
sys.path.insert(0,str(E/'app92'))
from replay import C,A,SP
from frozen91 import Frozen91
from proposal92 import overlap
from data92 import checked,load_image,box384,mask48,VAL
import torch
import torch.nn.functional as F
torch.set_num_threads(4)
torch.set_grad_enabled(False)
records=json.loads((P/'subset.json').read_bytes())
db=checked(A/'inputs/instances_nogoogle.json')
idx=checked(A/'checks/indices.json')
rgb=checked(A/'checks/rgb.json')
old=Frozen91(C,SP)
w=old.w
def linear(x,key):return F.linear(x,w[key+'.weight'],w.get(key+'.bias'))
def box(p,vis):
 v=(p[...,None]*vis).sum(1)
 for i in range(3):
    v=linear(v,'bbox_embed.layers.'+str(i))
    if i<2:v=F.relu(v)
 return v.sigmoid()
def get(r):
 for folder in [L/'20261206-author-error45/images',L/'20261208-errors65/images',L/'proposal28/audit30/images',L/'20261215-single82/val82/cases',L/'20261217-mixed87/inputs',L.parent/'tmp/jpeg87']:
    f=folder/('COCO_train2014_%012d.jpg'%r['image_id'])
    if not f.exists():continue
    try:return load_image(f,r,rgb[str(r['image_id'])])
    except ValueError:continue
 raise ValueError('image missing')
assert len(records)%3==0
results=[]
for start in range(0,len(records),6):
 rec=records[start:start+6]
 assert all(x['split'] in VAL and x['row'] in idx[x['split']] for x in rec)
 rows=[db[x['split']][x['row']] for x in rec]
 f=old(torch.stack([get(r) for r in rows]),[r['expressions'][0] for r in rows],torch.tensor([[r['width'],r['height']] for r in rows]))
 pp=(f['scores']*old.scale).softmax(-1)
 vis=linear(f['layers'][-1],'visu_proj')
 assert (box(pp,vis)-f['coarse']).abs().max()<1e-4
 for j in range(0,len(rec),3):
    a,alt,b=rows[j:j+3]
    assert a['image_id']==alt['image_id']==b['image_id'] and a['bbox']==alt['bbox'] and a['bbox']!=b['bbox']
    ma,mb=mask48(a),mask48(b)
    g=lambda x:F.avg_pool2d(x[None,None],2)[0,0].flatten().double()
    left,right=g((ma-mb).relu()),g((mb-ma).relu())
    assert (left+right<=1.000001).all()
    u=pp[j:j+3].double()
    p=u[0]; a1=p*left; b1=p*right
    sa,sb=a1.sum(),b1.sum()
    ratio=((u@left)/((u@(left+right)).clamp_min(1e-30)))
    def transfer(r):
        t=(sa+sb)
        return p-a1-b1+t*(r*a1/sa.clamp_min(1e-30)+(1-r)*b1/sb.clamp_min(1e-30))
    v=vis[j].unsqueeze(0)
    donor=u[1]
    # A mask-weighted distribution from the successful alternate, standardized to own A+B mass.
    inside=donor*left
    donor_shape=p-a1-b1+(sa+sb)*(ratio[1]*inside/inside.sum().clamp_min(1e-30)+(1-ratio[1])*b1/sb.clamp_min(1e-30))
    uniform=p-a1-b1+(sa+sb)*left/left.sum().clamp_min(1e-30)
    opts=dict(unchanged=p,identity=transfer(ratio[0]),opposite=transfer(ratio[2]),half=transfer(.5),
              ninety=transfer(.9),all_target=transfer(1.),donor_ratio=transfer(ratio[1]),
              donor_inside=donor_shape,uniform_inside=uniform,full_map=donor,
              uniform_target=left/left.sum().clamp_min(1e-30),donor_target=inside/inside.sum().clamp_min(1e-30),
              rival_map=u[2])
    pr=torch.stack(list(opts.values())).float()
    assert (pr.sum(1)-1).abs().max()<1e-5 and pr.min()>-1e-6
    bb=box(pr,v)
    assert (bb[0]-bb[1]).abs().max()<1e-4
    target=box384(a)
    scores=dict(zip(opts,overlap(bb,target).tolist()))
    for name,p1,v1 in [('values_only',p,vis[j+1]),('both',donor,vis[j+1]),('rival_values',p,vis[j+2]),
                       ('donor_map_rival_values',donor,vis[j+2])]:
        scores[name]=float(overlap(box(p1[None].float(),v1[None])[0],target))
    assert abs(scores['both']-float(overlap(f['coarse'][j+1],target)))<1e-4
    results.append(dict(split=rec[j]['split'],image=a['image_id'],row=rec[j]['row'],own_share=float(ratio[0]),
                    donor_share=float(ratio[1]),combined=float(sa+sb),alt_iou=float(overlap(f['coarse'][j+1],target)),scores=scores))
 print(len(results),flush=True)
(P/'intervention.json').write_text(json.dumps(results,indent=2))
