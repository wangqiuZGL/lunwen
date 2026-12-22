"""Rebuild the clean full schedule, check partitions and collect image digests in first-use order."""
from pathlib import Path
import sys,os,json,hashlib
from types import SimpleNamespace
D=Path(__file__).resolve().parent
T=(D.parent/'exp103') if (D.parent/'exp103/pins.json').is_file() else D.parents[1]/'tmp/exp103'
sys.path[:0]=[str(T),str(T/'app')]
from data95 import Corpus,VAL,key,load_image
from helpers import sha
def read(p):return json.loads(p.read_bytes())
def digest(x):return hashlib.sha256(json.dumps(x).encode()).hexdigest()
def source():
    assert sha(T/'pins.json')=='08a595871f5d12abd6fa6c9e371e66f938433cd4161ed1b7f33453b17824a678'
    for name,h in read(T/'pins.json').items():assert sha(T/name)==h,name
    return Corpus(SimpleNamespace(assets=T/'data',indices=T/'data'))
def freeze(c):
    ref=read(T/'app/protocol96.json')
    ids={c.train[j]['image_id'] for j in c.fit['full']}
    assert len(ids)==24407
    reg={}
    prev=set(c.fit['full'])
    plan=[]
    cover=set()
    for e in range(10):
        assert digest(c.schedule('pilot',epoch=e,seed=95001))==ref['schedules'][e]
        rows=c.schedule('full',epoch=e,seed=95001)
        assert len(rows)==113701 and len(rows[-(len(rows)%32):])==5
        seen=set()
        for j,q,g in rows:
            x=c.train[j]
            assert j in prev and x['expressions'][q].strip()
            seen.add(x['image_id'])
            cover.add((j,q))
            if e==0:reg[str(x['image_id'])]=c.rgb[x['image_id']]
        assert seen==ids
        assert sum(g for j,q,g in rows)==56848
        for i in range(0,len(rows),32):
            b=rows[i:i+32]
            m=sum(g for j,q,g in b)
            assert m%4==0 and m<=16 and all(g for j,q,g in b[:m])
            for l in range(0,m,4):
                u,v,w,z=[key(c.train[j]) for j,q,g in b[l:l+4]]
                assert u==v and w==z and u!=w and u[0]==w[0]
        plan.append(digest(rows))
        print(e+1,plan[-1],len(cover),flush=True)
        if e==0:
            for k in VAL:
                assert len(c.val[k])==ref['val_sizes'][k]
                for x in c.val[k]:reg[str(x['image_id'])]=c.rgb[x['image_id']]
            assert len(reg)==26973
            assert not {reg[str(i)] for i in ids}.intersection(reg[str(x['image_id'])] for k in VAL for x in c.val[k])
            assert all(reg[i]==h for i,h in read(T/'app/images96.json').items())
            (D/'images.json').write_bytes(json.dumps(reg).encode())
    assert len(set(plan))==10
    result=dict(epochs=10,seed=95001,train_images=len(ids),train_samples=113701,steps=3554,
                pairs=14212,total_updates=35540,schedules=plan,unique_query_positions=len(cover),
                registry=sha(D/'images.json'),val_sizes=ref['val_sizes'])
    (D/'plan.json').write_bytes(json.dumps(result,indent=2).encode())
if __name__=='__main__':
    if not __debug__:raise RuntimeError()
    freeze(source())
