"""CPU validation only. Check file integrity, metrics and annotated distractor hits."""
from pathlib import Path
import hashlib,json,torch
from collections import defaultdict
from geometry95 import overlap
P=Path(__file__).resolve().parent
D=P/'evidence'
A=P.parent/'20261218-full90/app'
torch.set_num_threads(2)
manifest=json.loads((D/'server_sha256.json').read_bytes())
assert all(hashlib.sha256((D/name).read_bytes()).hexdigest()==sha for name,sha in manifest.items())
assert (D/'pilot.exit').read_text().strip()=='0' and (D/'pilot.log').read_text().strip().endswith('DONE AC')
idx=json.loads((A/'checks/indices.json').read_bytes())
db=json.loads((A/'inputs/instances_nogoogle.json').read_bytes())
def load(f):return torch.load(f,map_location='cpu',weights_only=True)
def check(d,stats,k):
    assert d['row'].tolist()==idx[k]
    rows=[db[k][j] for j in idx[k]]
    assert d['id'].tolist()==[r['image_id'] for r in rows]
    gt=d['gt']
    box=d['box']
    z=overlap(box,gt)
    vals=[float(v.double().mean()*100) for v in (z>=.5,z>=.75,z)]
    assert all(abs(v-stats[j])<1e-6 for v,j in zip(vals,['acc50','acc75','miou']))
    ids=defaultdict(list)
    for i,r in enumerate(rows):ids[r['image_id']].append(i)
    cats=torch.tensor([r['category_id'] for r in rows])
    groups=[torch.tensor(v) for v in ids.values()]
    a=torch.cat([v.repeat_interleave(len(v)) for v in groups])
    b=torch.cat([v.repeat(len(v)) for v in groups])
    bad=(z[a]<.5)&(overlap(gt[a],gt[b])<.1)&(overlap(box[a],gt[b])>=.5)
    return dict(wrong_object=int(a[bad].unique().numel()),wrong_same_category=int(a[bad&(cats[a]==cats[b])].unique().numel()))
out={}
for arm in 'AC':
    state=load(D/arm/'model10.pt')
    assert all(torch.isfinite(t).all() for t in state.values())
    assert sum(t.numel() for t in state.values())==11050887+28*28*2
    out[arm]={}
    for epoch in (2,6,10):
        pack=load(D/arm/f'val{epoch}.pt')
        metrics=json.loads((D/arm/f'val{epoch}.json').read_bytes())['splits']
        out[arm][epoch]={k:check(pack[k],metrics[k],k) for k in metrics}
print('files',len(manifest),'all verified')
print(out)
(D/'wrong_object.json').write_text(json.dumps(out,indent=2))
