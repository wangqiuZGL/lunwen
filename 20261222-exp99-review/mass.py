"""Diagnose target versus most competitive same-category rival on val. No fitting."""
from pathlib import Path
import sys, json, torch, collections
import torch.nn.functional as F
D=Path(__file__).resolve().parent
r=D.parent
sys.path.insert(0,str(r/'20261221-exp96/app'))
from data95 import checked, mask56, raw_iou, VAL
from geometry95 import overlap
torch.set_num_threads(2)
db=checked(r/'20261218-full90/app/inputs/instances_nogoogle.json')
results={}
for k in VAL:
    y=torch.load(r/('20261221-exp98/result/'+k+'.pt'),map_location='cpu',weights_only=True)
    rows=[db[k][i] for i in y['row'].tolist()]
    assert [x['image_id'] for x in rows]==y['id'].tolist()
    grouped=collections.defaultdict(dict)
    def key(x):return x['image_id'],x['category_id']
    for j,x in enumerate(rows):grouped[key(x)].setdefault(tuple(x['bbox']),j)
    c=collections.Counter()
    labels={}
    def mask(j):
        if j not in labels:labels[j]=F.avg_pool2d(mask56(rows[j])[None,None],2).flatten()
        return labels[j]
    logits=y['zP'].float()
    wh=y['wh'].float()
    sizes=(448*wh/wh.amax(1,keepdim=True)).round()
    start=((448-sizes)//2)
    grid=torch.arange(28)*16+8
    valid=(grid>=start[:,:,None])&(grid<(start+sizes)[:,:,None])
    keep=(valid[:,1,:,None]&valid[:,0,None,:]).flatten(1)
    z=logits.masked_fill(~keep,-1.e4)
    prob=z.softmax(-1)
    good=overlap(y['PPP'],y['gt'])>=.5
    for j,x in enumerate(rows):
        b=tuple(x['bbox'])
        candidates=grouped[key(x)]
        others=[t for box,t in candidates.items() if raw_iou(b,box)<.1]
        if not others:continue
        a=mask(candidates[b])
        m=torch.stack([mask(t) for t in others])
        pos=(a-m).clamp_min(0)
        neg=(m-a).clamp_min(0)
        valid_pairs=(pos.sum(1)>.05)&(neg.sum(1)>.05)
        pos,neg=pos[valid_pairs],neg[valid_pairs]
        others=torch.tensor(others)[valid_pairs]
        if not len(others):continue
        avg=((pos/pos.sum(1,keepdim=True)-neg/neg.sum(1,keepdim=True))*logits[j]).sum(1)
        mass=((pos-neg)*prob[j]).sum(1)
        index=int(mass.argmin())
        if ((pos[index]+neg[index])*prob[j]).sum()<1e-8:
            c['too_little_mass']+=1
            continue
        # The 95 ranking margin is 1, but it is a soft penalty. Count both thresholds.
        hit=bool(good[j])
        wrong=not hit and bool((overlap(y['PPP'][j],y['gt'][others])>=.5).any())
        for name,accept in dict(all=True, mean_wins=avg[index]>0, mean_loses=avg[index]<=0,
            mass_loses=mass[index]<0, hidden=(avg[index]>0)&(mass[index]<0),
            hidden_strong=(avg[index]>=1)&(mass[index]<0),
            hidden_all=(avg.min()>=1)&(mass[index]<0)).items():
            if accept:
                c[name]+=1
                c[name+'_wrong_object']+=int(wrong)
                c[name+'_miss']+=int(not hit)
    results[k]=dict(c)
    print(k,c['all'],c['hidden'],c['hidden_miss'],c['hidden_strong'],c['hidden_strong_miss'])
total=sum((collections.Counter(z) for z in results.values()),collections.Counter())
print(total)
(D/'mass.json').write_text(json.dumps(dict(by_split=results,total=total),indent=2)+'\n')

