"""Secondary check on actual train pairs from the fixed 96-P cache."""
from prepare import *
import sys
sys.path.insert(0,str(root/'20261221-exp96/app'))
from data95 import box448
torch.set_num_threads(1)
assets=root/'20261218-full90/app'
raw=(assets/'inputs/instances_nogoogle.json').read_bytes()
assert sha(raw)=='b5760bc94c56840929129a3273f84638915c79f062ad242b47a64b87cc95f9a7'
db=json.loads(raw);del raw
idx=json.loads((assets/'checks/indices.json').read_bytes())
train=set(idx['train'])
rgbindex=json.loads((assets/'checks/rgb.json').read_bytes())
blocked={rgbindex[str(db[s][j]['image_id'])] for s in idx if s!='train' for j in idx[s]}
db=db['train']
raw=(root/'20261221-exp98/result/scan_rows.json').read_bytes()
assert sha(raw)=='8e8c03d0e5fe2286f9371eb2d831ba86c3b288ca440c12ead4b67cd6a73a9d90'
rows=json.loads(raw)['rows']
out={};miss=eligible=0
for j in range(0,2048,4):
    group=rows[j:j+4]
    im=group[0][0]
    a=load(root.parent/'tmp/logits99-a4fa8363005c'/f'{im}.pt')
    assert a['sha']=='a4fa8363005cd5bc08bfedc07d4ae5b99f615ffd00b2265128901d6320344ab5'
    assert rgbindex[str(im)] not in blocked and a['id']==im and a['pairs']==[(v[1],v[2]) for v in group]
    assert all(k in train and db[k]['image_id']==im for k,q in a['pairs'])
    rec=[db[k] for k,q in a['pairs']]
    text=[' '.join(db[k]['expressions'][q].lower().split()) for k,q in a['pairs']]
    for q in (0,2):
        assert all(rec[q][k]==rec[q+1][k] for k in ['bbox','mask','category_id']) and text[q]!=text[q+1]
    vals=overlap(a['final'],torch.stack([box448(t) for t in rec])).reshape(2,2)
    miss+=int((vals<.5).sum())
    eligible+=int(((vals<.5)&(vals.flip(1)>=.75)).sum())
    if j+4 in (256,2048):
        out[str(j+4)]=dict(miss=miss,eligible=eligible)
assert miss==118
print(out)
(D/'coverage96.json').write_text(json.dumps(out,indent=2)+'\n')
