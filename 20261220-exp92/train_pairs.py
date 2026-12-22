"""Construct a reproducible train-only index of interchangeable targets and paraphrases. No training."""
import json,hashlib,collections,itertools,random
from pathlib import Path
P=Path(__file__).resolve().parent
A=P.parent/'20261218-full90/app'
meta=json.loads((P.parent/'20261218-full91/completed/identity.json').read_bytes())
data=(A/'inputs/instances_nogoogle.json').read_bytes()
assert hashlib.sha256(data).hexdigest()==meta['audit']['source']
db=json.loads(data)
plan=json.loads((A/'checks/indices.json').read_bytes())
rgb={int(i):v for i,v in json.loads((A/'checks/rgb.json').read_bytes()).items()}
assert hashlib.sha256(json.dumps(rgb,sort_keys=True).encode()).hexdigest()==meta['audit']['images_sha']
assert hashlib.sha256(json.dumps(plan,sort_keys=True).encode()).hexdigest()==meta['audit']['plan_sha']
train=db['train']
heldout={rgb[r['image_id']] for k in plan if k!='train' for r in db[k]}
targets=collections.defaultdict(dict)
meanings=collections.defaultdict(set)
cats={}
rows=collections.Counter()
for j in plan['train']:
 r=train[j]; i=r['image_id']; assert rgb[i] not in heldout
 key=(i,tuple(r['bbox']))
 cats[key]=r['category_id'];rows[key]+=1
 for q,s in enumerate(r['expressions']):
  text=' '.join(s.lower().split())
  if not text:continue
  meanings[i,text].add(key)
  targets[key].setdefault(text,(j,q))
singles={k:[pair for s,pair in items.items() if len(meanings[k[0],s])==1] for k,items in targets.items()}
def overlaps(a,b):
 x,y,w,h=a;u,v,r,s=b
 area=max(0,min(x+w,u+r)-max(x,u))*max(0,min(y+h,v+s)-max(y,v))
 return area/(w*h+r*s-area)
groups=collections.defaultdict(list)
for k in targets:
 if len(singles[k])>=2:groups[k[0],cats[k]].append(k)
edges=[]; incident=set()
for group in groups.values():
 for a,b in itertools.combinations(group,2):
  if overlaps(a[1],b[1])>=.1:continue
  edges.append([singles[a][:2],singles[b][:2]])
  incident.update((a,b))
assert len(set(tuple(tuple(tuple(p) for p in obj) for obj in pair) for pair in edges))==len(edges)
summary=dict(train_rows=len(plan['train']),unique_boxes=len(targets),unique_expr=sum(map(len,targets.values())),two_clean=sum(len(v)>=2 for v in singles.values()),pairs=len(edges),eligible_boxes=len(incident),eligible_rows=sum(rows[k] for k in incident),eligible_images=len({i for i,b in incident}),unique_eligible_phrases=sum(len(singles[k]) for k in incident))
ns=[len(train[j]['expressions']) for j in plan['train']]
summary['phrases']=sum(ns)
for start,end in [(2,10),(10,30)]:
 seen=set()
 for ep in range(start,end):
  rng=random.Random(87001+ep*1000003)
  for j,n in enumerate(ns):seen.add((j,rng.randrange(n)))
  if ep+1 in (10,24,30):summary['seen_slots_'+str(ep+1)]=len(seen)
print(summary)
(P/'train_pairs.json').write_text(json.dumps(dict(seed=87001,sha=meta['audit']['source'],plan_sha=meta['audit']['plan_sha'],pairs=edges),separators=(',',':')))
(P/'coverage.json').write_text(json.dumps(summary,indent=2))
