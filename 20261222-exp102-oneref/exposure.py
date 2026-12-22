"""How many actual sampled image, box, phrase triplets match RefCOCO+?"""
import json,sys,random,statistics,torch
from pathlib import Path
from collections import Counter
D=Path(__file__).resolve().parent
R=D.parent
sys.path.insert(0,str(R/'20261221-exp96/app'))
from data95 import checked
from helpers import sha
src=R/'20261217-mixed87/inputs/unc+_train.pth'
assert sha(src)=='8d0bbb091cb587bc43e81d50f5b230804997de0726a9e1e1d73455e44cf484ac'
a=R/'20261218-full90/app'
db=checked(a/'inputs/instances_nogoogle.json')['train']
idx=checked(a/'checks/indices.json')['train']
plan=json.loads((R/'20261218-full91/completed/identity.json').read_bytes())
assert plan['seed']==87001
def key(i,b,s):return i,tuple(b),' '.join(s.lower().split())
plus=Counter(key(int(name[-16:-4]),box,s) for name,wh,box,s,mask in torch.load(src,map_location='cpu',weights_only=True))
assert sum(plus.values())==120191 and len({v[0] for v in plus})==16992
images={db[i]['image_id'] for i in idx}
eligible=Counter({k:n for k,n in plus.items() if k[0] in images})
mixed=Counter()
flags=[]
for j in idx:
    r=db[j]
    items=[key(r['image_id'],r['bbox'],s) for s in r['expressions']]
    mixed.update(items)
    flags.append([item in plus for item in items])
assert sum(mixed.values())==287604 and len(flags)==113701
def count(epoch):
    rng=random.Random(plan['seed']+epoch*1000003)
    return sum(v[rng.randrange(len(v))] for v in flags)
draws=[count(epoch) for epoch in range(10,30)]
out=dict(single_per_epoch=sum(plus.values()),single_available_by_image=sum(eligible.values()),
         missing_from_mixed=sum((eligible-mixed).values()),total_mixed_pool=sum(mixed.values()),mixed_per_epoch=len(idx),
         mixed_draws_matching_plus_by_full_epoch=draws,mean_matching_plus=statistics.mean(draws),
         share_of_mixed_matching_plus=statistics.mean(draws)/len(idx),
         relative_to_single=statistics.mean(draws)/sum(plus.values()))
print(out)
(D/'exposure.json').write_text(json.dumps(out,indent=2)+'\n')
