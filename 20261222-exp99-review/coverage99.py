"""Training coverage only. No images, model inference, fit or optimizer."""
import json,random,sys,hashlib
from pathlib import Path
from collections import defaultdict,Counter
from types import SimpleNamespace
D=Path(__file__).resolve().parent
r=D.parent
d=r/'20261221-exp96'
sys.path.insert(0,str(d/'app'))
from data95 import Corpus, key
c=Corpus(SimpleNamespace(assets=r/'20261218-full90/app',indices=r/'20261220-exp92'))
def text(j,q):
    return ' '.join(c.train[j]['expressions'][q].lower().split())
def identity(j,q):return (key(c.train[j]),text(j,q))
def img(j):return c.train[j]['image_id']
def digest(s):return hashlib.sha256(json.dumps(s).encode()).hexdigest()
def one(stage,epochs):
    pool=c.fit[stage]
    choices=defaultdict(list)
    for j in pool:
        choices[img(j)].append(j)
    allphr={identity(j,q) for j in pool for q in range(len(c.train[j]['expressions']))}
    allobj={key(c.train[j]) for j in pool}
    freq=Counter()
    def balance(spec,e):
        # Same pair, same natural row, same image. Change only natural expression id.
        rng=random.Random(99000+e)
        freq.update(identity(j,q) for j,q,b in spec if b)
        new=[]
        for j,q,b in spec:
            if not b:
                ids=list(range(len(c.train[j]['expressions'])))
                rng.shuffle(ids)
                q=min(ids,key=lambda t:freq[identity(j,t)])
                freq[identity(j,q)]+=1
            new.append((j,q,b))
        return new
    stats={k:Counter() for k in ('old','balanced')}
    trace=[]
    for e in range(epochs):
        spec=c.schedule(stage,epoch=e,seed=95001)
        if stage=='pilot':
            assert digest(spec)==json.loads((d/'result/P'/f'train{e+1}.json').read_text())['schedule']
        alt=balance(spec,e)
        assert len(spec)==len(alt)==len(pool)
        assert all(j==a and b==flag and (not b or q==t) for (j,q,b),(a,t,flag) in zip(spec,alt))
        line=dict(epoch=e+1,balanced_sha256=digest(alt))
        for k,seq in [('old',spec),('balanced',alt)]:
            sample=[identity(j,q) for j,q,_ in seq]
            stats[k].update(sample)
            line[k]=dict(unique_epoch=len(set(sample)),unique_cumulative=len(stats[k]),
                         unseen=len(allphr)-len(stats[k]),covered_pct=100*len(stats[k])/len(allphr),
                         objects=len({x[0] for x in stats[k]}))
        trace.append(line)
    return dict(sets=len(choices),rows=len(pool),objects=len(allobj),phrases=len(allphr),trace=trace)
if __name__=='__main__':
    z={stage:one(stage,10 if stage=='pilot' else 1) for stage in ('pilot','full')}
    (D/'coverage.json').write_text(json.dumps(z,indent=2)+'\n')
    for stage,items in z.items():
        print(stage,items['sets'],items['rows'],items['objects'],items['phrases'])
        for t in items['trace']:
            if t['epoch'] in (1,2,6,10):print(t['epoch'],t['old'],t['balanced'])

