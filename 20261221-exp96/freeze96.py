"""Pin the original C inputs and replay all ten samplers on the CPU."""
import os,sys,json,shutil,hashlib,random
from pathlib import Path
from types import SimpleNamespace
os.environ['CUDA_VISIBLE_DEVICES']=''
P=Path(__file__).resolve().parent
src=P.parent/'20261220-exp95/evidence'
dst=P/'app'
dst.mkdir(exist_ok=True)
rd=lambda p:json.loads(p.read_bytes())
h=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
ref=rd(src/'server_sha256.json')
for name,digest in ref.items():
    if name.endswith('.py'):
        assert h(src/name)==digest
        shutil.copyfile(src/name,dst/name)
sys.path.insert(0,str(dst))
from data95 import Corpus,VAL,key
c=Corpus(SimpleNamespace(assets=P.parent/'20261218-full90/app',indices=P.parent/'20261220-exp92'))
pilot=set(c.fit['pilot'])
base=rd(P.parent/'20261217-diagnosis89/pilot/replay/identity.json')
pool=sorted({c.train[j]['image_id'] for j in c.fit['full']})
random.Random(base['seed']).shuffle(pool)
old=set(pool[:len(pool)//5])
oldrows=[j for j in c.fit['full'] if c.train[j]['image_id'] in old]
assert hashlib.sha256(json.dumps(oldrows,separators=(',',':')).encode()).hexdigest()==base['train_indices']
ids={c.train[j]['image_id'] for j in pilot}
val={r['image_id'] for k in VAL for r in c.val[k]}
assert len(ids)==4880 and len(val)==2566 and not ids&val
record=dict(schedules=[],val_sizes={k:len(c.idx[k]) for k in VAL},train_images=len(ids),val_images=len(val),
    train_rows=len(pilot),old89=dict(images=len(old),shared_images=len(old&ids),shared_rows=len(pilot&set(oldrows))),
    train_seconds={},per_epoch=710,sources={n:ref[n] for n in ref if n.endswith('.py')})
for a in 'AC':
    for e in (2,6,10):
        for ext in ['pt','json']:
            n=f'{a}/val{e}.{ext}'
            assert h(src/n)==ref[n]
    record['train_seconds'][a]=sum(rd(src/a/f'train{i}.json')['seconds'] for i in range(1,11))
for epoch in range(10):
    schedule=c.schedule('pilot',epoch=epoch,seed=95001)
    assert len(schedule)==22710 and {c.train[j]['image_id'] for j,q,p in schedule}==ids
    digest=hashlib.sha256(json.dumps(schedule).encode()).hexdigest()
    for a in 'AC':
        rel=f'{a}/train{epoch+1}.json'
        assert h(src/rel)==ref[rel] and rd(src/rel)['schedule']==digest
    pairs=0
    for i in range(0,len(schedule),32):
        b=schedule[i:i+32]
        n=sum(g for j,q,g in b)
        assert n%4==0 and n<=16 and all(g for j,q,g in b[:n])
        assert all(j in pilot and c.train[j]['expressions'][q].strip() for j,q,g in b)
        for l in range(0,n,4):
            w,x,y,z=[key(c.train[j]) for j,q,g in b[l:l+4]]
            assert w==x and y==z and w!=y and w[0]==y[0]
            pairs+=1
    assert pairs==2838
    if epoch==0:
        examples=[]
        for j,q,g in schedule[:4]:
            r=c.train[j]
            examples.append(dict(row=j,q=q,id=r['image_id'],text=r['expressions'][q]))
        record['first_group']=examples
    record['schedules'].append(digest)
record['paired_groups_per_epoch']=pairs
record['matched_95']=True
(dst/'protocol96.json').write_text(json.dumps(record,indent=2),encoding='utf8')
(dst/'images96.json').write_text(json.dumps({i:c.rgb[i] for i in sorted(ids|val)}),encoding='utf8')
print({k:v for k,v in record.items() if k not in ('sources','schedules','first_group')})
