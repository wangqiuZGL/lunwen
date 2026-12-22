from pathlib import Path
import json,sys,torch,hashlib
D=Path(__file__).resolve().parent
R=D.parent
sys.path[:0]=[str(D),str(R/'20261218-full91/app')]
from compare103 import paired,VAL,read,scores
from readout82 import iou
torch.set_num_threads(2)
rgb=read(R/'20261221-exp96/app/images96.json')
good=read(R/'20261222-exp102-oneref/validation_rgb_disjoint.json')
old=read(R/'20261222-exp102-oneref/baseline91.json')
latest,_=scores(D/'M103',10)
ref={}
from data95 import checked,box448
db=checked(R/'20261218-full90/app/inputs/instances_nogoogle.json')
for k in VAL:
 path=R/f'20261218-full91/completed/select_{k}.pt'
 assert hashlib.sha256(path.read_bytes()).hexdigest()==old[k]['sha256']
 d=torch.load(path,map_location='cpu',weights_only=True)
 assert torch.equal(d['cache']['row'],latest[k]['row'])
 hits=torch.stack([(iou(d['predictions']['edge'+str(i)],d['cache']['target'])>=0.5).double() for i in (84001,84002,84003)]).mean(0)
 assert abs(float(hits.mean())*100-old[k]['all'])<1e-6
 rows=[db[k][j] for j in d['cache']['row'].tolist()]
 ids=torch.tensor([r['image_id'] for r in rows])
 assert torch.equal(ids,latest[k]['id']) and all(len(r['expressions'])==1 for r in rows)
 gt=torch.stack([box448(r) for r in rows])
 assert torch.equal(gt,latest[k]['gt'])
 assert torch.equal(d['cache']['wh'].float(),torch.tensor([[r['width'],r['height']] for r in rows]).float())
 # Same validation rows. Paired statistic uses separately scored outcomes, with 448 targets as row identifiers.
 ref[k]={'hit':hits,'id':ids,'row':d['cache']['row'],'gt':gt}
out={scope:paired(ref,latest,mask,rgb) for scope,mask in [('all',None),('disjoint',good)]}
for s in out:assert abs(out[s]['delta']-(read(D/'scores.json')['10']['macro_acc50'][s]-old['macro_acc50'][s]))<1e-6
print(out)
(D/'comparison91.json').write_text(json.dumps(out,indent=2)+'\n')
