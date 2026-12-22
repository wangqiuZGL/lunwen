"""Paired RefCOCO+ validation evidence. Line up 85 and 91 by image, query and target."""
from pathlib import Path
from collections import defaultdict,Counter
import csv,sys,json,torch,numpy as np
D=Path(__file__).resolve().parent
R=D.parent
sys.path.insert(0,str(R/'20261218-full91/app'))
sys.path.insert(0,str(R/'20261221-exp96/app'))
from readout82 import iou
from data95 import checked
torch.set_num_threads(2)
k='val_refcocoplus_unc'
a=R/'20261218-full90/app'
B=R/'20261215-full85'
db=checked(a/'inputs/instances_nogoogle.json')
idx=checked(a/'checks/indices.json')
rgb=checked(a/'checks/rgb.json')
clean=json.loads((D/'validation_rgb_disjoint.json').read_bytes())[k]
def load(p):return torch.load(p,weights_only=True,map_location='cpu')
t=load(B/'val.pt')['target']
base=list(csv.DictReader((B/'val_paired.csv').open(encoding='utf-8-sig',newline='')))
m=load(R/'20261218-full91/completed/official_val_refcocoplus_unc.pt')
c=m['cache']
assert len(t)==len(base)==len(db[k])==10758 and c['row'].tolist()==list(range(len(t)))
def norm(s):return ' '.join(s.lower().split())
manifest=json.loads((R/'20261212-full-S/completed_actual/training/selected_val/manifest.json').read_bytes())
group=defaultdict(list)
for i,row in enumerate(base):
    assert int(row['index'])==i
    assert row['image']==manifest[i]['image'] and norm(row['phrase'])==norm(manifest[i]['phrase'])
    group[int(row['image'][-16:-4]),norm(row['phrase']),tuple(manifest[i]['raw_xywh'])].append(i)
order=[]
for j,r in enumerate(db[k]):
    pp=group[r['image_id'],norm(r['expressions'][0]),tuple(r['bbox'])]
    assert pp,(j,r['image_id'])
    i=min(pp,key=lambda z:(t[z]-c['target'][j]).abs().max().item())
    pp.remove(i)
    order.append(i)
assert sorted(order)==list(range(10758))
diff=(t[order]-c['target']).abs().amax(dim=1)
print('target max diff',float(diff.max()),'different',int((diff>1e-5).sum()))
assert diff.max()<.0031
h85=np.array([[float(base[i][f'edge_{seed}'])>=.5 for seed in range(84001,84004)] for i in order]).mean(1)
h91=torch.stack([(iou(m['predictions'][f'edge{seed}'],c['target'])>=.5).double() for seed in range(84001,84004)]).mean(0).numpy()
assert abs(h85.mean()*100-84.452)<.001 and abs(h91.mean()*100-85.50226)<.001
pred85=load(B/'results/val_pred.pt')
def score85(target):
    return torch.stack([(iou(pred85[f'edge_{s}']['clipped'][order],target)>=.5).double() for s in range(84001,84004)]).mean(0).numpy()
assert np.allclose(score85(t[order]),h85)
original=h85.mean()*100
h85=score85(c['target'])
tokens=[rgb[str(r['image_id'])] for r in db[k]]
def stats(js):
    _,groups=np.unique([tokens[i] for i in js],return_inverse=True)
    n=np.bincount(groups)
    total=np.bincount(groups,weights=(h91-h85)[js])
    rng=np.random.default_rng(102)
    estimates=[]
    for _ in range(50):
        draw=rng.integers(len(n),size=(100,len(n)))
        estimates.extend(100*total[draw].sum(1)/n[draw].sum(1))
    return dict(n=len(js),images=len(n),single=100*h85[js].mean(),mixed=100*h91[js].mean(),
                delta=100*(h91-h85)[js].mean(),paired_rgb_ci95=np.percentile(estimates,[2.5,97.5]).tolist())
out=dict(original85=original,original91=h91.mean()*100,targets_different_over_1e5=int((diff>1e-5).sum()),max_abs_coord_diff=float(diff.max()),
         full_common91=stats(list(range(len(t)))),local=stats(idx[k]),disjoint=stats(clean),shared=stats(sorted(set(idx[k])-set(clean))))
print(out)
(D/'compare85.json').write_text(json.dumps(out,indent=2)+'\n')
