"""Independent server-side split audit, using the actual RGB files."""
import sys,json,hashlib,collections,random
from pathlib import Path
from PIL import Image
root=Path('/root/exp87')
def sha(b):return hashlib.sha256(b).hexdigest()
p=root/'checks/pixels'
db=json.loads((root/'mixed87/inputs/instances_nogoogle.json').read_bytes())
plan=json.loads((p/'indices.json').read_text())
baseline=json.loads((root/'mixed87/audit/indices.json').read_text())
stats=json.loads((p/'audit.json').read_text())
assert sha((p/'indices.json').read_bytes())==stats['plan_sha']
source=collections.defaultdict(set)
for key,rows in db.items():
    for r in rows:source[r['image_id']].add(key)
rgb={};aliases=collections.defaultdict(list)
for idx,i in enumerate(sorted(source)):
    f=root/'images'/('COCO_train2014_%012d.jpg'%i)
    with Image.open(f) as im:
        h=hashlib.sha256(str(im.size).encode())
        h.update(im.convert('RGB').tobytes())
    rgb[i]=h.hexdigest()
    aliases[rgb[i]].append(i)
    if idx%5000==0:print(idx,flush=True)
assert sha(json.dumps(rgb,sort_keys=True).encode())==stats['images_sha']
(p/'rgb.json').write_text(json.dumps(rgb,sort_keys=True))
def pool(key,ix):
    return {rgb[db[key][j]['image_id']] for j in ix}
def union(prefix,filtered):
    return set().union(*(pool(k,plan[k] if filtered else range(len(db[k]))) for k in db if k.startswith(prefix)))
test=union('test',False)
val=union('val',False)
train=union('train',True)
clean=union('val',True)
assert not (train & (val|test) or clean & test)
changes={}
for key,rows in db.items():
    blocked=(test|val if key=='train' else test if key.startswith('val') else set())
    assert plan[key]==[j for j,r in enumerate(rows) if rgb[r['image_id']] not in blocked]
    delta=set(baseline[key])-set(plan[key])
    if delta:changes[key]=dict(count=len(delta),ids=sorted({rows[j]['image_id'] for j in delta}))
groups=[{i:sorted(source[i]) for i in group} for group in aliases.values() if len(group)>1]
images=sorted({db['train'][j]['image_id'] for j in plan['train']})
random.Random(87001).shuffle(images)
selected=set(images[:len(images)//5])
pilot=[j for j in plan['train'] if db['train'][j]['image_id'] in selected]
assert not pool('train',pilot)&(val|test)
report=dict(duplicates=groups,changes=changes,clean_train_eval_shared=len(train&(val|test)),
    clean_val_test_shared=len(clean&test),test_queries=sum(len(db[k]) for k in db if k.startswith('test')),
    unique_rgb=len(aliases),train_rgb=len(train),pilot_images=len(selected),pilot_rgb=len(pool('train',pilot)),
    pilot_records=len(pilot),pilot_phrases=sum(len(db['train'][j]['expressions']) for j in pilot))
(p/'independent.json').write_text(json.dumps(report,indent=2))
print(report)
