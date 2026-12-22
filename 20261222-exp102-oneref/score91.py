"""Re-score the full-data 384 control. Average scores across seeds, never boxes."""
from pathlib import Path
import json,sys,statistics,torch
D=Path(__file__).resolve().parent
R=D.parent
sys.path.insert(0,str(R/'20261218-full91/app'))
sys.path.insert(0,str(R/'20261221-exp96/app'))
from readout82 import iou
from data95 import checked,VAL
from helpers import sha
src=R/'20261218-full91/completed'
idx=checked(R/'20261218-full90/app/checks/indices.json')
keep=json.loads((D/'validation_rgb_disjoint.json').read_bytes())
ref=json.loads((src/'val.json').read_bytes())
torch.set_num_threads(2)
out={}
for k in VAL:
    p=src/f'select_{k}.pt'
    obj=torch.load(p,map_location='cpu',weights_only=True)
    cache=obj['cache']
    row=cache['row'].tolist()
    assert row==idx[k]
    good=set(keep[k])
    mask=torch.tensor([j in good for j in row])
    assert mask.sum()==len(good)
    vals=[]
    for i in range(84001,84004):
        tag=f'edge{i}'
        hit=(iou(obj['predictions'][tag],cache['target'])>=.5).double()
        assert abs(100*hit.mean().item()-ref[k][tag]['acc50'])<1e-6
        vals.append(hit)
    h=torch.stack(vals).mean(0)
    out[k]=dict(all=100*h.mean().item(),shared=100*h[~mask].mean().item(),disjoint=100*h[mask].mean().item(),sha256=sha(p))
out['macro_acc50']={name:statistics.mean(out[k][name] for k in VAL) for name in ('all','shared','disjoint')}
print(out)
(D/'baseline91.json').write_text(json.dumps(out,indent=2)+'\n')
