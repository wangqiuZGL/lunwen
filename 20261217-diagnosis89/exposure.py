from pathlib import Path
import json,sys,collections,math,hashlib
p=Path('../20261217-mixed87').resolve()
sys.path.insert(0,str(p))
from data87 import subset,pairs_for,read
from runtime_state78 import json_sha
import zipfile,pickle
class Safe(pickle.Unpickler):
 def find_class(self,m,n):raise ValueError((m,n))
src=p/'inputs/unc+_train.pth'
assert hashlib.sha256(src.read_bytes()).hexdigest()=='8d0bbb091cb587bc43e81d50f5b230804997de0726a9e1e1d73455e44cf484ac'
with zipfile.ZipFile(src) as z:
 old=Safe(z.open(next(s for s in z.namelist() if s.endswith('data.pkl')))).load()
def key(i,b,q):return (int(i),tuple(b),' '.join(q.lower().split()))
plus=collections.Counter(key(r[0][-16:-4],r[2],r[3]) for r in old)
db=read(p/'inputs/instances_nogoogle.json')
rows=db['train']
plan=json.loads((p/'deployment/checks/pixels/indices.json').read_text())
meta=json.loads((p/'launch/runs/mixed20_S_box_87001/identity.json').read_text())
sel=subset(rows,plan['train'],20,87001)
assert json_sha(sel)==meta['train_indices']
def trip(j,q):
 r=rows[j];return key(r['image_id'],r['bbox'],r['expressions'][q])
def counts(idx):
 allpairs=pairs_for(db,'train',idx)
 c=collections.Counter(trip(*a) for a in allpairs)
 return dict(rows=len(idx),descriptions=len(allpairs),matched_plus_multiset=sum((c&plus).values()),matched_plus_any=sum(n for k,n in c.items() if k in plus))
out={'full':counts(plan['train']),'pilot':counts(sel),'epochs':[]}
seen=set()
for ep in range(10):
 pairs=pairs_for(db,'train',sel,ep,87001)
 seen.update(pairs)
 out['epochs'].append(dict(epoch=ep+1,matches=sum(trip(*a) in plus for a in pairs),seen=len(seen),updates=math.ceil(len(sel)/(512 if ep<2 else 192))))
out['total_match']=sum(e['matches'] for e in out['epochs'])
print(out)
Path('exposure.json').write_text(json.dumps(out,indent=2))

hist=p.parent/'20261211-single78/actual/single_group_evidence78'
m=(hist/'assets/train_manifest/train_manifest.json').read_bytes()
assert hashlib.sha256(m).hexdigest()=='b2e4035877335b4ae68fb0feef62811a420d815042d6f2d73f675581a0b74a8e'
manifest=json.loads(m)
prev={int(x['image'][-16:-4]) for x in manifest}
now={rows[j]['image_id'] for j in sel}
status=json.loads((hist/'full78_control_S/S/status.json').read_text())['history']
out['old_steps']=sum(x['updates'] for x in status)
out['overlap_images']=len(prev&now)
out['old_images']=len(prev)
out['old_matched']=sum((x['image'],x['phrase'])==(old[x['source_index']][0],old[x['source_index']][3]) for x in manifest)
out['old_eval_overlap_by_id']={k:len(prev&{r['image_id'] for r in v}) for k,v in db.items() if k!='train'}
out['old_plus_images_in_clean_train']=len(prev&{rows[j]['image_id'] for j in plan['train']})
print({k:v for k,v in out.items() if k!='epochs'})
Path('exposure.json').write_text(json.dumps(out,indent=2))
