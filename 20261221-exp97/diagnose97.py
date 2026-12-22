"""Post-hoc geometric checks on validation predictions only. No fitting or threshold search."""
from pathlib import Path
import os,sys,json
os.environ['CUDA_VISIBLE_DEVICES']=''
P=Path(__file__).resolve().parent
sys.path.insert(0,str(P.parent/'20261221-exp96/app'))
from compare96 import VAL,read,scores,torch,mean
from geometry95 import xy,clip,overlap
torch.set_num_threads(2)
db=read(P.parent/'20261218-full90/app/inputs/instances_nogoogle.json')
roots={'C':P.parent/'20261220-exp95/evidence/C','P':P.parent/'20261221-exp96/result/P'}
def as_box(v):
    a,b=v.chunk(2,-1)
    return torch.cat([(a+b)*.5,b-a],-1)
def cnt(mask):return int(mask.sum())
def summarize(x,k):
    rows=[db[k][i] for i in x['row'].tolist()]
    wh=torch.tensor([[r['width'],r['height']] for r in rows],dtype=torch.double)
    assert [r['image_id'] for r in rows]==x['id'].tolist()
    raw=x['coarse']
    size=raw[:,2:].repeat(1,2)
    start=xy(raw)
    truth=x['gt']
    target=xy(truth)
    final=x['box']
    clipped=clip(raw,wh).float()
    area=truth[:,2:].prod(1)*wh.amax(1).square()/wh.prod(1)
    small=area<.1
    z0=overlap(clipped,truth)
    z1=overlap(final,truth)
    diff=target-start
    cap=.25*size
    demand=diff.abs()/cap.clamp_min(1e-7)
    # This label-assisted projection is diagnostic. Independent per-side movement, then actual clipping.
    near=start+torch.maximum(-cap,torch.minimum(cap,diff))
    reachable=overlap(clip(as_box(near),wh).float(),truth)
    # Enlarge each side's feasible interval to cover the image clip and its fallback.
    # Moving one side toward the target cannot lower IoU (holding the others fixed).
    span=(448*wh/wh.amax(1,keepdim=True)).round()
    lo=((448-span)//2)/448
    hi=lo+span/448
    low=start-cap
    high=start+cap
    # Outer intervals include the clipped case and the original box fallback from clip().
    low=torch.minimum(hi.float().repeat(1,2),low)
    high=torch.maximum(lo.float().repeat(1,2),high)
    ideal=as_box(torch.maximum(low,torch.minimum(high,target)))
    bound=overlap(ideal,truth)
    assert (bound>=z1-2e-5).all() and (bound>=reachable-2e-5).all()
    from collections import defaultdict
    groups=defaultdict(list)
    for i,r in enumerate(rows):groups[r['image_id']].append(i)
    cats=torch.tensor([r['category_id'] for r in rows])
    groups=list(map(torch.tensor,groups.values()))
    i=torch.cat([v.repeat_interleave(len(v)) for v in groups])
    j=torch.cat([v.repeat(len(v)) for v in groups])
    wrong=torch.zeros_like(small)
    wrong[i[(z1[i]<.5)&(cats[i]==cats[j])&(overlap(truth[i],truth[j])<.1)&(overlap(final[i],truth[j])>=.5)]]=True
    zero=overlap(raw,truth)<=0
    out={}
    for name,m in [('all',small|~small),('small',small),('larger',~small)]:
        mid=m&(z1>=.5)&(z1<.75)
        weak=m&(z1<.5)
        matched=(z0>=.5)&m
        entry=dict(n=cnt(m),mid=cnt(mid),mid_cannot=cnt(mid&(bound<.75-2e-5)),
           mid_can=cnt(mid&(reachable>=.75)),mid_exact=cnt(mid&(demand.amax(1)<=1)),
           mid_partial=cnt(mid&(demand.amax(1)>1)&(reachable>=.75)),
           below50=cnt(weak),cannot50=cnt(weak&(bound<.5-2e-5)),can50=cnt(weak&(reachable>=.5)),
           wrong_same=cnt(wrong&m),wrong_blocked=cnt(wrong&m&(bound<.5-2e-5)),
           wrong_zero=cnt(wrong&m&zero),weak_zero=cnt(weak&zero),weak_blocked_nonzero=cnt(weak&(bound<.5-2e-5)&~zero),
           lost75=cnt(m&(z0>=.75)&(z1<.75)),fixed75=cnt(m&(z0<.75)&(z1>=.75)),
           wrong_way=cnt(mid&((xy(clipped)-target).abs()<(xy(final)-target).abs()-1e-5).any(1)),
           clip50=cnt(matched),clip75=cnt(m&(z0>=.75)),atleast1_overflow=cnt(matched&(demand.amax(1)>1)),
           all_overflow=cnt(matched&(demand.amin(1)>1)))
        out[name]=entry
    return out
cats97={}
dims={}
res={}
for e in [2,6,10]:
    res[e]={}
    for title,root in roots.items():
        pack,_=scores(root,e)
        if e==10 and title=='P':
            cats97={k:[db[k][i]['category_id'] for i in pack[k]['row'].tolist()] for k in VAL}
            dims={k:[[db[k][i]['width'],db[k][i]['height']] for i in pack[k]['row'].tolist()] for k in VAL}
        v={k:summarize(pack[k],k) for k in VAL}
        v['counts']={g:{s:sum(v[k][g][s] for k in VAL) for s in v[VAL[0]][g]} for g in ('all','small','larger')}
        res[e][title]=v
        if e==10:print(title,v['counts']['small'],v['counts']['all'])
(P/'reach97.json').write_text(json.dumps(res,indent=2))

(P/'app/valwh97.json').write_text(json.dumps(dims))

(P/'app/valcat97.json').write_text(json.dumps(cats97))
