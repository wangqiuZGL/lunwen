"""Deterministic image-level development contract. Builds no model or data cache."""
import json,hashlib,collections,math
from pathlib import Path
P=Path(__file__).resolve().parent
A=P.parent/'20261218-full90/app'
read=lambda p:json.loads(p.read_bytes())
audit=read(P.parent/'20261218-full91/completed/identity.json')['audit']
idx=read(A/'checks/indices.json')
rgb={int(k):v for k,v in read(A/'checks/rgb.json').items()}
digest=lambda o:hashlib.sha256(json.dumps(o,sort_keys=True).encode()).hexdigest()
assert digest(idx)==audit['plan_sha'] and digest(rgb)==audit['images_sha']
src=(A/'inputs/instances_nogoogle.json').read_bytes()
assert hashlib.sha256(src).hexdigest()==audit['source']
db=json.loads(src)
tr=db['train']
held={rgb[row['image_id']] for k in idx if k!='train' for row in db[k]}
by=lambda j:rgb[tr[j]['image_id']]
units=sorted(set(map(by,idx['train'])),key=lambda s:hashlib.sha256(('exp92-r1:'+s).encode()).hexdigest())
assert not set(units)&held
# 5% for gate calibration only. Pilot subset is nested in remaining fit pool.
part={v:('cal' if i<len(units)//20 else 'pilot' if i<len(units)//20+len(units)//5 else 'extension') for i,v in enumerate(units)}
out={k:[j for j in idx['train'] if part[by(j)]==k] for k in ['cal','pilot','extension']}
valid=set(idx['train']);pairs=read(P/'train_pairs.json')
assert pairs['sha']==audit['source'] and pairs['plan_sha']==audit['plan_sha']
pairids=collections.defaultdict(list)
for i,pair in enumerate(pairs['pairs']):
 ids={by(j) for group in pair for j,q in group}
 assert len(ids)==1 and all(j in valid and 0<=q<len(tr[j]['expressions']) for group in pair for j,q in group)
 pairids[part[ids.pop()]].append(i)
assert sum(map(len,out.values()))==len(valid)
metadata={}
for k,l in out.items():
 metadata[k]=dict(rgb_groups=len(set(map(by,l))),images=len(set(tr[j]['image_id'] for j in l)),rows=len(l),slots=sum(len(tr[j]['expressions']) for j in l),pairs=len(pairids[k]),step32=math.ceil(len(l)/32))
print(metadata)
(P/'pilot.json').write_text(json.dumps(dict(source=audit['source'],plan=audit['plan_sha'],rgb=audit['images_sha'],pairs_sha=digest(pairs),stats=metadata,rows=out,pair_ids=pairids),separators=(',',':')))
(P/'pilot_counts.json').write_text(json.dumps(metadata,indent=2))
