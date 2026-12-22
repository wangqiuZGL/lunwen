import json,hashlib
from pathlib import Path
root=Path('../20261217-mixed87')
db=json.loads((root/'inputs/instances_nogoogle.json').read_bytes())
pix=root/'deployment/checks/pixels'
rgb=json.loads((pix/'rgb.json').read_bytes())
plan=json.loads((pix/'indices.json').read_bytes())
ids={r['image_id'] for r in db['train']}
for v in json.load(open('audit.json')).values():
 assert hashlib.sha256(str(sorted(ids)).encode()).hexdigest()==v['id_digest']
token=lambda r:rgb[str(r['image_id'])]
block={rgb[str(i)] for i in ids}
res={}
for k,js in plan.items():
 if k=='train':continue
 assert all(len(db[k][j]['expressions'])==1 for j in js)
 rows=[j for j in js if token(db[k][j]) not in block]
 res[k]=rows
 print(k,len(rows),len({token(db[k][j]) for j in rows}))
for mode in ['val','test']:
 print(mode,sum(len(v) for k,v in res.items() if k.startswith(mode)))
assert not set(token(db[k][j]) for k,v in res.items() if k.startswith('val') for j in v)&set(token(db[k][j]) for k,v in res.items() if k.startswith('test') for j in v)
Path('diagnostic_indices.json').write_text(json.dumps(res,sort_keys=True))

