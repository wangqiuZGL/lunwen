"""CPU-only, no inference. Validation diagnostics, never loads test predictions."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
import torch, math, json, sys
from pathlib import Path
from statistics import mean
from collections import defaultdict, Counter
P=Path(__file__).resolve().parent
sys.path.insert(0,str(P.parent/'20261220-exp93/app93'))
from geometry93 import overlap,xy
torch.set_num_threads(3)
D=P.parent/'20261220-exp94/results'
R=P.parent/'20261218-full91/completed'
A=P.parent/'20261218-full90/app'
db=json.loads((A/'inputs/instances_nogoogle.json').read_bytes())
idx=json.loads((A/'checks/indices.json').read_bytes())
splits=['val_refcoco_unc','val_refcocoplus_unc','val_refcocog_umd']
def load(p):return torch.load(p,weights_only=True,map_location='cpu')
def rate(x):return 100*x.double().mean().item()
def n(x):return int(x.sum())
def audit(k):
    d=load(D/('verified_'+k+'.pt'))
    r=load(R/('select_'+k+'.pt'))
    g=d['gt']
    assert sorted(d['row'].tolist())==sorted(idx[k]) and r['cache']['row'].tolist()==idx[k]
    rev={j:i for i,j in enumerate(idx[k])}
    ix=torch.tensor([rev[j] for j in d['row'].tolist()])
    assert torch.equal(r['predictions']['edge84001'][ix],d['91'])
    assert torch.allclose(g,r['cache']['target'][ix],atol=1e-6,rtol=0)
    c=r['cache']['pred'][ix]
    rows=[db[k][j] for j in d['row'].tolist()]
    assert [i['image_id'] for i in rows]==d['id'].tolist()
    cat=torch.tensor([i['category_id'] for i in rows])
    views=torch.stack([d[key] for key in ('91','368','448')],1)
    z=overlap(views,g[:,None])
    ok=z>=.5
    first=ok[:,0]
    hit=ok.any(1)
    fail=~hit
    pred=d['confidence']
    chosen=overlap(pred,g)>=.5
    assert (chosen<=hit).all()
    best=z.max(1).values
    other=((overlap(views[:,1:],views[:,:1])<.5)&ok[:,1:]).any(1)
    meta=json.loads((D/'verified94.json').read_bytes())['splits'][k]
    assert abs(rate(first)-meta['direct']['a50'])<1e-6 and abs(rate(chosen)-meta['confidence']['a50'])<1e-6
    images=defaultdict(list)
    objects=defaultdict(list)
    txt=[]
    for j,r0 in enumerate(rows):
        images[r0['image_id']].append(j)
        objects[r0['image_id'],r0['category_id'],tuple(r0['bbox'])].append(j)
        txt.append(' '.join(r0['expressions'][0].lower().split()))
    groups=[torch.tensor(v) for v in images.values()]
    a=torch.cat([v.repeat_interleave(len(v)) for v in groups])
    b=torch.cat([v.repeat(len(v)) for v in groups])
    far=overlap(g[a],g[b])<.1
    def flags(cond):
        x=torch.zeros(len(g),dtype=torch.bool)
        x[a[cond]]=True
        return x
    def wrong(box):return flags(far&(overlap(box[a],g[b])>=.5))&(overlap(box,g)<.5)
    coarse_wrong=wrong(c)&~first
    same_wrong=flags(far&(overlap(views[a],g[b,None])>=.5).all(1))
    same_class=flags(far&(overlap(views[a],g[b,None])>=.5).all(1)&(cat[a]==cat[b]))
    alt=torch.zeros_like(hit)
    has_alt=alt.clone()
    for js in objects.values():
        for j in js:
            diff=[i for i in js if txt[i]!=txt[j]]
            has_alt[j]=bool(diff)
            alt[j]=any(bool(first[i]) for i in diff)
    # Necessary interval coverage only. Baseline FP32 proxy for the decoder seed.
    reach=.16*sum(math.exp(.24*i) for i in range(4))+.75*math.exp(.96)
    extent=c[:,2:]*reach
    def cover(e):
        t,u=xy(g).clamp(0,1).chunk(2,1)
        return ((torch.minimum(u,c[:,:2]+e)-torch.maximum(t,c[:,:2]-e)).clamp_min(0).prod(1)/(u-t).prod(1).clamp_min(1e-9))
    limited=cover(extent)<.4999
    outside=cover(c[:,2:].clamp_min(1/24)+1/24)==0
    split=json.loads((D/'measure0_head.json').read_bytes())['splits'][k]['91']['n']
    def part(m):
        return dict(base=rate(first[m]),confidence=rate(chosen[m]),oracle=rate(hit[m]),
           veto_oracle=rate((first|other)[m]),near_miss_pp=rate((fail&(best>=.3))[m]),
           all_low_pp=rate((best<.1)[m]),alt_pp=rate((fail&alt)[m]),miss_all_pp=rate(fail[m]))
    allrows=part(slice(None))
    off=load(R/('official_'+k+'.pt'))
    target=off['cache']['target']
    assert off['cache']['row'].tolist()==list(range(len(db[k]))) and len(target)==len(db[k])
    assert torch.allclose(target[d['row']],g,atol=1e-6,rtol=0)
    obox=off['predictions']['edge84001']
    official=dict(total=len(target),missing=len(target)-len(g),base=rate(overlap(obox,target)>=.5),
        mismatches=n((overlap(obox[d['row']],g)>=.5)!=first),
        optimistic=100*(1-n(fail)/len(target)),veto_optimistic=100*(1-n(~(first|other))/len(target)))
    # Avoid best-of-many bias. Average over unique unambiguous sibling expressions.
    meanings=defaultdict(set)
    for key,js in objects.items():
        for j in js:meanings[key[0],txt[j]].add(key)
    prob=torch.full((len(g),),float('nan'),dtype=torch.double)
    for key,js in objects.items():
        for j in js:
            if len(meanings[key[0],txt[j]])!=1 or not txt[j]:continue
            clean={txt[i]:i for i in js if txt[i] and txt[i]!=txt[j] and len(meanings[key[0],txt[i]])==1}
            if clean:prob[j]=first[list(clean.values())].double().mean()
    def sibling(m):
        s=prob[m & prob.isfinite()]
        return dict(n=len(s),expected_pct=rate(s),all_correct=n(s==1),none_correct=n(s==0))
    siblings=dict(fail=sibling(fail),wrong=sibling(fail&same_wrong),base_ok=sibling(first))
    counts=dict(rows=len(g),miss91=n(~first),recoverable=n(hit&~first),fixed=n(chosen&~first),
        broken=n(first&~chosen),miss_all=n(fail),miss_under01=n(best<.1),miss_03_05=n(fail&(best>=.3)),
        miss_same_wrong=n(fail&same_wrong),miss_same_class_wrong=n(fail&same_class),miss_has_alt=n(fail&has_alt),
        miss_alt_success=n(fail&alt),miss_low_alt_success=n((best<.1)&alt),
        miss_same_wrong_alt_success=n(fail&same_wrong&alt),miss_same_wrong_has_alt=n(fail&same_wrong&has_alt),
        coarse_wrong=n(coarse_wrong),coarse_unreachable=n(coarse_wrong&limited),
        coarse_outside=n(coarse_wrong&outside),coarse_alt=n(coarse_wrong&alt),coarse_any=n(coarse_wrong&hit))
    return dict(all=allrows,confirm=part(slice(split,None)),counts=counts,official=official,siblings=siblings)
results={k:audit(k) for k in splits}
for part in ['all','confirm','counts']:
    results[part]={j:(sum if part=='counts' else mean)(results[k][part][j] for k in splits) for j in results[splits[0]][part]}
results['official_macro']={j:mean(results[k]['official'][j] for k in splits) for j in ['base','optimistic','veto_optimistic']}
print(results['official_macro'])
for k in splits:print(k,results[k]['official'],results[k]['siblings'])
(P/'diagnosis.json').write_text(json.dumps(results,indent=2),encoding='utf-8')
