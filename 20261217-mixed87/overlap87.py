"""Cross-dataset overlap audit without looking at model outputs."""
import json,sys
from collections import Counter
from data87 import *
def norm(s):return ' '.join(s.lower().split())
def keys(rr):
    image=set();box=set();query=set();triplet=set()
    for r in rr:
        i=r['image_id'];b=(i,tuple(r['bbox']))
        image.add(i);box.add(b)
        for s in r['expressions']:
            query.add((i,norm(s)));triplet.add((b,norm(s)))
    return dict(images=image,image_box=box,image_phrase=query,image_box_phrase=triplet)
def inspect(db,plan):
    tr=keys(db['train'])
    info={}
    for k,part in [(k,db[k]) for k in VAL+TEST]+[('test_union',[r for key in TEST for r in db[key]]),('eval_union',[r for key in VAL+TEST for r in db[key]])]:
        ev=keys(part)
        info[k]={a:len(v&ev[a]) for a,v in tr.items()}
    a=db['train']
    pilots=subset(a,plan['train'],20,87001)
    def stats(ix):
        rr=[a[j] for j in ix]
        return dict(rows=len(rr),phrases=sum(len(r['expressions']) for r in rr),unique={k:len(v) for k,v in keys(rr).items()},
                    hist=dict(Counter(len(r['expressions']) for r in rr)))
    return dict(overlap_before=info,clean=stats(plan['train']),pilot=stats(pilots))
if __name__=='__main__':
    db=read(sys.argv[1])
    plan,_=audit(db,inspect_masks=False)
    result=inspect(db,plan)
    print(json.dumps(result,indent=2))

