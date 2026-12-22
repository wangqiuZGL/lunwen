"""Intersect current train and validation indices with archived OneRef COCO ID digests."""
import json,sys,hashlib
from pathlib import Path
D=Path(__file__).resolve().parent
R=D.parent
sys.path.insert(0,str(R/'20261221-exp96/app'))
from data95 import checked,VAL
A=R/'20261218-full90/app'
db=checked(A/'inputs/instances_nogoogle.json')
rgb=checked(A/'checks/rgb.json')
idx=checked(A/'checks/indices.json')
pilot=checked(R/'20261220-exp92/pilot.json')['rows']['pilot']
ids={r['image_id'] for r in db['train']}
sha=hashlib.sha256(str(sorted(ids)).encode()).hexdigest()
for record in json.loads((R/'20261217-oneref88/audit.json').read_bytes()).values():
    assert record['id_digest']==sha and len(ids)==record['images']==28158
pixels={rgb[str(i)] for i in ids}
def check(k,js):
    rows=[db[k][j] for j in js]
    images={r['image_id'] for r in rows}
    hit=[rgb[str(r['image_id'])] in pixels for r in rows]
    return dict(images=len(images),shared_ids=len(images&ids),rows=len(js),
                rows_on_shared_rgb=sum(hit),remaining_rows=len(js)-sum(hit)),[j for j,v in zip(js,hit) if not v]
out={'upstream_coco_image_ids_sha256':sha,'upstream_images':len(ids),'pilot':check('train',pilot)[0],'full':check('train',idx['train'])[0]}
keep={}
for k in VAL:
    assert all(len(db[k][i]['expressions'])==1 for i in idx[k])
    out[k],keep[k]=check(k,idx[k])
out['validation_rows']=sum(len(idx[k]) for k in VAL)
out['validation_remaining']=sum(map(len,keep.values()))
assert out['validation_rows']==24554
print(json.dumps(out,indent=2))
(D/'overlap.json').write_text(json.dumps(out,indent=2)+'\n')
(D/'validation_rgb_disjoint.json').write_text(json.dumps(keep)+'\n')
