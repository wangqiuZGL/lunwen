"""Check sample coverage in same 10-epoch schedule, and validation strata. No test evaluation."""
from auditpaths98 import *
from data95 import Corpus,key
from types import SimpleNamespace
import sentencepiece,collections
x=H.parent/'20261218-full90/app'
c=Corpus(SimpleNamespace(assets=x,indices=H.parent/'20261220-exp92'))
sp=sentencepiece.SentencePieceProcessor(model_file=str(H.parent/'20261220-exp95/evidence/beit3.spm'))
from functools import lru_cache
@lru_cache(None)
def length(s):return len(sp.encode(s.lower(),out_type=int))
pilot=c.fit['pilot']
rows={(j,i) for j in pilot for i,v in enumerate(c.train[j]['expressions'])}
seen=collections.Counter()
pairs=collections.Counter()
def item(sample):
    j,q=sample
    r=c.train[j]
    return key(r),' '.join(r['expressions'][q].lower().split())
def detail(f):
    if not f:return {}
    return dict(exposures=sum(f.values()),unique_rows=len({i for i,j in f}),unique_pairs=len(f),
      unique_object_text=len(set(map(item,f))),objects=len({item(p)[0] for p in f}),max_repeats=max(f.values()),
      images=len({c.train[j]['image_id'] for j,q in f}),
      trunc_percent=100*sum(n for (j,q),n in f.items() if length(c.train[j]['expressions'][q])>18)/sum(f.values()))
history=[]
for e in range(10):
    seq=c.schedule('pilot',epoch=e,seed=95001)
    assert hashlib.sha256(json.dumps(seq).encode()).hexdigest()==plan['schedules'][e]
    seen.update((j,q) for j,q,_ in seq)
    pairs.update((j,q) for j,q,g in seq if g)
    history.append(detail(seen))
assert seen.keys()<=rows
print('pilot',detail(collections.Counter(rows)),'seen',history[0],history[-1],'pairs',detail(pairs),flush=True)
res=dict(train=detail(collections.Counter(rows)),history=history,paired=detail(pairs),natural=detail(seen-pairs))
res['val']={}
pa,pb=[scores(f,10)[0] for f in dirs]
for k in VAL:
    a,b=pa[k],pb[k]
    wh=torch.tensor(whs[k],dtype=torch.double)
    length_t=torch.tensor([length(r['expressions'][0]) for r in c.val[k]])
    counts=collections.Counter((r['image_id'],r['category_id']) for r in c.val[k])
    idx=collections.defaultdict(list)
    for i,r in enumerate(c.val[k]):idx[(r['image_id'],r['category_id'])].append(i)
    same=torch.zeros(len(length_t),dtype=torch.bool)
    for ids in idx.values():
        if len(ids)<2:continue
        boxes=a['gt'][ids]
        same[ids]=(overlap(boxes[:,None],boxes[None])<.1).any(1)
    attrs={}
    for name,m in [('all',length_t>=0),('trunc',length_t>18),('notrunc',length_t<=18),('short',length_t<=6),('mid',(length_t>6)&(length_t<=12)),('long',length_t>12),('rival',same),('no_rival',~same)]:
        info={'n':int(m.sum())}
        for tag,obj in [('P',a),('R',b)]:
            old=overlap(clip(obj['coarse'],wh).float(),obj['gt'])>=.5
            hit=obj['hit'].bool()
            info[tag]=[int((m&h).sum()) for h in (old,hit,(~old)&hit,old&(~hit))]
        attrs[name]=info
    print(k,{i:attrs[i] for i in ['all','trunc','rival','no_rival']})
    res['val'][k]=attrs
(H/'exposure98.json').write_text(json.dumps(res,indent=2))
