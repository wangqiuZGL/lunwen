"""CPU only. Compare public upstream manifests with the pinned split and real 89 scores."""
from pathlib import Path
import json,hashlib
from collections import Counter
def read(p):return json.loads(Path(p).read_text())
def sha(x):return hashlib.sha256(x).hexdigest()
old=Path('../20261217-oneref88')
root=Path('app/checks')
assert read('evidence/live_tree.json')==read(old/'tree.json')
assert Path('evidence/rec.head').read_bytes()[:5000001]==(old/'rec.head').read_bytes()
shapes=read(old/'runtime.json')
result={}
for tag in ['rec','final']:
    info=read(old/(tag+'.json'))
    native=info['model']
    common=set(native)&set(shapes)
    assert all(native[k]==shapes[k] for k in common)
    assert set(shapes)-common=={'auxiliary78.bias','auxiliary78.log_scale'}
    result[tag]=dict(n=len(common),backbone=sum(k.startswith('beit3.') for k in common),extra=sorted(set(native)-common),regression=info['args']['use_regress_box'])
path=Path('app/inputs/instances_nogoogle.json')
assert sha(path.read_bytes())=='b5760bc94c56840929129a3273f84638915c79f062ad242b47a64b87cc95f9a7'
db=read(path)
rgb=read(root/'rgb.json')
plan=read(root/'indices.json')
assert sha((root/'indices.json').read_bytes())=='6cd53ca3471033f7ebc0ba603674124217d621b35dd7e8878a9987ddff83ba19'
assert sha((root/'rgb.json').read_bytes())=='1ca0c792d50b8ef12c054de197f4c8a9c5eca7774370a33951849e55170266ab'
def pixels(k,idx):return {rgb[str(db[k][j]['image_id'])] for j in idx}
raw_ids=sorted({r['image_id'] for r in db['train']})
for k,d in read(old/'audit.json').items():
    assert d['id_digest']==sha(str(raw_ids).encode())
    result[k]={'images':len(raw_ids),'training_ids_hash':d['id_digest']}
tr=pixels('train',plan['train'])
up={rgb[str(i)] for i in raw_ids}
V=set();T=set()
for prefix,acc in [('val',V),('test',T)]:
    keys=[k for k in db if k.startswith(prefix)]
    full=set().union(*(pixels(k,range(len(db[k]))) for k in keys))
    for k in keys:
        acc.update(pixels(k,plan[k]))
        assert not tr & pixels(k,range(len(db[k])))
    result[prefix]={'upstream_rgb_full':len(up&full),'upstream_rgb_clean':len(up&acc),'train_rgb_full':len(tr&full)}
assert not V&T
result['val_test_rgb']=len(V&T)
result['rows']=len(plan['train'])
result['images']=len({db['train'][j]['image_id'] for j in plan['train']})
result['q']=sum(len(db['train'][j]['expressions']) for j in plan['train'])
v=read('../20261217-diagnosis89/pilot/replay/val.json')
result['scores89']={mode:[sum(a[mode][m] for a in v.values())/3 for m in ['acc50','acc75','miou']] for mode in ['coarse','geometry','edge']}
Path('evidence/audit90.json').write_text(json.dumps(result,indent=2))
print(result)
