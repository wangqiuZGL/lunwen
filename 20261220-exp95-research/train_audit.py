"""Count natural positive pairs in training only. No model or sampling over eval."""
from pathlib import Path
from itertools import combinations,product
from collections import defaultdict,Counter
import json,re,hashlib
P=Path(__file__).resolve().parent
A=P.parent/'20261218-full90/app'
pilot=json.loads((P.parent/'20261220-exp92/pilot.json').read_bytes())
def verified(p,name):
    raw=(A/p).read_bytes()
    assert hashlib.sha256(raw).hexdigest()==pilot[name]
    return json.loads(raw)
db=verified('inputs/instances_nogoogle.json','source')
idx=verified('checks/indices.json','plan')
rgb=verified('checks/rgb.json','rgb')
blocked={rgb[str(r['image_id'])] for k in idx if k!='train' for r in db[k]}
def audit(js):
    utter=defaultdict(set)
    senses=defaultdict(set)
    masks=defaultdict(set)
    image=set()
    for j in js:
        r=db['train'][j]
        i=r['image_id']
        h=rgb[str(i)]
        assert h not in blocked
        image.add(i)
        key=i,r['category_id'],tuple(r['bbox'])
        masks[key].add(json.dumps(r['mask'],sort_keys=True))
        for s in r['expressions']:
            text=tuple(re.findall(r"[a-z0-9']+",s.lower()))
            if not text:continue
            senses[h,text].add(key[1:])
            utter[key].add(text)
    by=defaultdict(list)
    for key,items in utter.items():
        clean={s for s in items if len(senses[rgb[str(key[0])],s])==1}
        if len(clean)>=2 and len(masks[key])==1:by[key[:2]].append((key[2],clean))
    sets=defaultdict(set)
    counts=Counter()
    diff=Counter()
    pos={'left','right','far','middle','center','top','bottom','front','back','first','second','third','last','behind','above','below','leftmost','rightmost','side','closest','nearest','next','lower','upper'}
    for (im,cat),objs in by.items():
        for ((x,y,w,h),a),((l,t,u,v),b) in combinations(objs,2):
            inter=max(0,min(x+w,l+u)-max(x,l))*max(0,min(y+h,t+v)-max(y,t))
            if inter>=.1*(w*h+u*v-inter):continue
            sets['paired'].add(im)
            counts['paired']+=1
            flags=set()
            for q,r in product(a,b):
                if len(q)!=len(r) or len(q)<2:continue
                different=[(a1,b1) for a1,b1 in zip(q,r) if a1!=b1]
                if len(different)!=1:continue
                p=tuple(sorted(different[0]))
                diff[p]+=1
                flags.add('one_word')
                if not (set(q+r)&pos):flags.add('one_word_filtered')
            for f in flags:
                sets[f].add(im)
                counts[f]+=1
    return dict(images=len(image),image_counts={k:len(s) for k,s in sets.items()},object_pairs=counts,
        most_common=diff.most_common(8),unique_word_pairs=sum(diff.values()))
result={k:audit(js) for k,js in [('pilot',pilot['rows']['pilot']),('full',idx['train'])]}
print(result)
(P/'train_audit.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
