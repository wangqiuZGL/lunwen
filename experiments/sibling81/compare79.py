"""Run from research workspace. Only validation predictions, no test splits."""
from pathlib import Path
import json, torch, collections
torch.set_num_threads(1)
def load(folder):
    p=Path('refine-logs')/folder
    return json.loads((p/'manifest.json').read_text()),torch.load(p/'predictions.pt',map_location='cpu',weights_only=False)
m,a=load('20261211-single78/actual/single_group_eval78/S_val')
n,b=load('20261213-scheme2-79/actual_1908/val_epoch10')
assert m==n and torch.equal(a['target'],b['target'])
anns=json.loads(Path('idea-stage/20261213-second-cpu/source_annotations/instances.json').read_text())['annotations']
def key(i,box):return i,tuple(round(x,2) for x in box)
cat={key(r['image_id'],r['bbox']):r['category_id'] for r in anns}
labels=[cat[key(int(r['image'][-16:-4]),r['raw_xywh'])] for r in m]
groups=collections.defaultdict(list)
for i,r in enumerate(m):groups[r['image']].append(i)
def xy(t):return torch.cat((t[:,:2]-t[:,2:]/2,t[:,:2]+t[:,2:]/2),1)
def iou(x,y):
    area=lambda t:(t[:,2:]-t[:,:2]).prod(-1)
    inter=(torch.minimum(x[:,None,2:],y[:,2:])-torch.maximum(x[:,None,:2],y[:,:2])).relu().prod(-1)
    return inter/(area(x)[:,None]+area(y)-inter).clamp_min(1e-9)
gt=xy(a['target'])
ok=torch.stack([d['iou'].view(-1)>=.5 for d in (a,b)])
pred=[xy(d['pred']) for d in (a,b)]
hit=torch.zeros_like(ok);same=hit.clone();eligible=hit[0].clone()
counts=collections.Counter()
for ids in groups.values():
    g=gt[ids];valid=iou(g,g)<.1
    c=torch.tensor([labels[i] for i in ids]);sc=c[:,None]==c
    eligible[ids]=(valid&sc).any(1)
    for j,p in enumerate(pred):
        h=(iou(p[ids],g)>=.5)&valid
        hit[j,ids]=h.any(1)&~ok[j,ids];same[j,ids]=(h&sc).any(1)&~ok[j,ids]
    for k in set(tuple(m[i]['raw_xywh']) for i in ids):
        rows=[i for i in ids if tuple(m[i]['raw_xywh'])==k]
        if len(set(m[i]['phrase'].lower().strip() for i in rows))<2:continue
        counts['objects']+=1
        for j in range(2):
            counts['all_correct_'+str(j)]+=int(ok[j,rows].all())
            counts['mixed_'+str(j)]+=int(ok[j,rows].any() and not ok[j,rows].all())
gain=~ok[0]&ok[1];lost=ok[0]&~ok[1]
assert (gain.sum(),lost.sum())==(688,690)
def changes(mask):return [int(mask.sum()),int((gain&mask).sum()),int((lost&mask).sum())]
def detail(h):return dict(errors=h.sum(1).tolist(),fixed=int((gain&h[0]).sum()),introduced=int((lost&h[1]).sum()))
print(json.dumps(dict(correct=ok.sum(1).tolist(),any_hit=detail(hit),same_hit=detail(same),same_candidate=changes(eligible),remaining=changes(~eligible),multi=counts),indent=2))
