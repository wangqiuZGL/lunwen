"""Fixed training-only diagnostics. Uses completed stream99 cache; no inference or updates."""
from pair_schedule import D,R,PairCycle,canonical,digest,Corpus,SimpleNamespace,key,json,hashlib,Counter,defaultdict
from data95 import box448,mask56
from geometry95 import overlap
import torch
import torch.nn.functional as F
import argparse

def history(c):
    cycle=PairCycle(c,'pilot',99003)
    info=json.loads((D/'pair_schedule.json').read_bytes())
    seen=[set(),set()]
    used=[set(),set()]
    for e,report in enumerate(info['trace']):
        base=c.schedule('pilot',epoch=e,seed=95001)
        for side,seq in enumerate([base,cycle.step(base,e)]):
            assert digest(seq)==report[('historical','cycle')[side]]['schedule']
            pairs=[(j,q) for j,q,p in seq if p]
            for i in range(0,len(pairs),4):
                a,b=key(c.train[pairs[i][0]]),key(c.train[pairs[i+2][0]])
                seen[side].add(canonical(a,b))
                for h in range(4):
                    used[side].add((*pairs[i+h],b if h<2 else a))
    return seen,used

def run(partial=None):
    torch.set_num_threads(1)
    upstream=R/'20261222-exp99-review'
    raw=R/'20261221-exp98/result/scan_rows.json'
    weights=R/'20261221-exp96/result/P/model10.pt'
    def hashed(p):
        with p.open('rb') as src:return hashlib.file_digest(src,'sha256').hexdigest()
    assert hashed(raw)=='8e8c03d0e5fe2286f9371eb2d831ba86c3b288ca440c12ead4b67cd6a73a9d90'
    assert hashed(weights)=='df88f5b2d2624030a5d9715895045b18ea7f4bc158a135515a719c8902bab4b7'
    h=hashlib.sha256()
    for path in [weights,raw,upstream/'stream99.py']:
        with path.open('rb') as src:
            while chunk:=src.read(1024*1024):h.update(chunk)
    name='logits99-'+h.hexdigest()[:12]
    cache=R.parent/'tmp'/name
    scan=json.loads(raw.read_bytes())['rows']
    assert len(scan)==2048 and len({a[0] for a in scan})==512
    if not partial:
        summary=json.loads((upstream/'grad_scan.json').read_bytes())
        assert summary['sha']==h.hexdigest() and summary['cache']==name and summary['images']==512
    plan=json.loads((upstream/'protocol99.json').read_bytes())
    for file,expected in plan['sources'].items():
        assert hashed(R/'20261221-exp96/app'/file)==expected
    c=Corpus(SimpleNamespace(assets=R/'20261218-full90/app',indices=R/'20261220-exp92'))
    seen,used=history(c)
    eligible=defaultdict(list)
    for choices in c.links['pilot'].values():
        for a,b in choices:
            eligible[a].append(b)
            eligible[b].append(a)
    tally=Counter()
    images=Counter()
    exposure=defaultdict(Counter)
    count=0
    for start in range(0,len(scan),4):
        rows=scan[start:start+4]
        image=rows[0][0]
        path=cache/f'{image}.pt'
        if partial and not path.exists():continue
        y=torch.load(path,map_location='cpu',weights_only=True)
        assert y['sha']==h.hexdigest() and y['id']==image and y['pairs']==[(a[1],a[2]) for a in rows]
        keys=[key(c.train[j]) for j,q in y['pairs']]
        assert keys[0]==keys[1] and keys[2]==keys[3] and keys[0]!=keys[2]
        def record(k):
            t=c.train[c.alias[k][0][0]]
            assert t['image_id']==image and key(t)==k
            return t
        all_keys=sorted(set(keys+eligible[keys[0]]+eligible[keys[2]]))
        masks={k:F.avg_pool2d(mask56(record(k))[None,None],2).flatten() for k in all_keys}
        boxes={k:box448(record(k)) for k in all_keys}
        assert torch.equal(y['mask'],torch.stack([masks[k] for k in keys]))
        wh=y['wh'].float()
        assert wh.tolist()==[[record(k)['width'],record(k)['height']] for k in keys]
        span=(448*wh/wh.amax(1,keepdim=True)).round()
        left=(448-span)//2
        grid=torch.arange(28)*16+8
        valid=(grid>=left[:,:,None]) & (grid<(left+span)[:,:,None])
        keep=(valid[:,1,:,None]&valid[:,0,None,:]).flatten(1)
        z=y['z'].float()
        assert torch.isfinite(z).all() and torch.isfinite(y['final']).all()
        w=z.masked_fill(~keep,-1e4).softmax(1)
        per_image=Counter()
        for i,(j,q) in enumerate(y['pairs']):
            k,other=keys[i],keys[i^2]
            candidates=[other]+sorted(set(eligible[k])-{other})
            assert other in eligible[k] and (j,q,other) in used[0]
            delta=masks[k]-torch.stack([masks[t] for t in candidates])
            p=delta.clamp_min(0)
            n=(-delta).clamp_min(0)
            ok=((p*keep[i]).sum(1)>.05)&((n*keep[i]).sum(1)>.05)
            margin=((p/p.sum(1,True).clamp_min(1e-6)-n/n.sum(1,True).clamp_min(1e-6))*z[i]).sum(1)
            flip=-(w[i]*delta).sum(1)
            lost=(flip>0)&ok
            weak=(margin<1)&ok
            bad=bool(overlap(y['final'][i],boxes[k])<.5)
            hit=(overlap(y['final'][i],torch.stack([boxes[t] for t in candidates]))>=.5)&ok&bad
            more=bool(ok[0] and not lost[0] and lost[1:].any())
            extra_weak=bool(ok[0] and not weak[0] and weak[1:].any())
            values=dict(rows=True,invalid_original=not ok[0],miss=bad,valid_multiple=ok.sum()>=2,
                        any_weak=weak.any(),any_weak_miss=weak.any() and bad,
                        extra_lost_original_weak=more and weak[0],extra_lost_extra_weak=more and extra_weak,
                        extra_lost_no_weak=more and not weak.any(),
                        any_lost_no_weak=lost.any() and not weak.any(),
                        any_lost_no_weak_hit=not weak.any() and (hit&lost).any(),
                        any_lost_miss=lost.any() and bad,any_lost_hit=(hit&lost).any(),
                        original_lost=lost[0],original_hidden=lost[0]&~weak[0],any_lost=lost.any(),
                        extra_lost=more,extra_lost_miss=more and bad,extra_lost_hit=more and (lost&hit).any(),
                        original_weak=weak[0],extra_weak=extra_weak,extra_weak_miss=extra_weak and bad,
                        extra_weak_hit=extra_weak and (weak&hit).any(),any_rival_hit=hit.any(),
                        original_hit=hit[0],additional_hit=not hit[0] and hit[1:].any())
            for field,value in values.items():
                per_image[field]+=int(value)
            if ok.any():
                top=candidates[flip.masked_fill(~ok,-torch.inf).argmax().item()]
                link=canonical(k,top)
                kind='never_paired' if link not in seen[0] else ('same_query' if (j,q,top) in used[0] else 'different_query')
                by=exposure[kind]
                by['rows']+=1
                by['miss']+=int(bad)
                by['extra_lost']+=int(more)
                by['extra_lost_miss']+=int(more and bad)
                by['top_wrong_box']+=int(hit[candidates.index(top)])
                by['cycle_pair']+=int(link in seen[1])
                by['cycle_query']+=int((j,q,top) in used[1])
                by['cycle_pair_extra_miss']+=int(more and bad and link in seen[1])
                by['cycle_query_extra_miss']+=int(more and bad and (j,q,top) in used[1])
        count+=1
        tally.update(per_image)
        images.update({k:int(v>0) for k,v in per_image.items()})
        if partial and count>=partial:break
    assert count and tally['rows']==4*count
    assert tally['extra_lost']==sum(tally['extra_lost_'+k] for k in ('original_weak','extra_weak','no_weak'))
    assert sum(z['rows'] for z in exposure.values())==count*4-tally['invalid_original']
    report=dict(partial=bool(partial),cache=name,updates=0,rows=tally,images=images,exposure=exposure)
    if not partial:
        assert count==512 and summary['hidden']==tally['original_hidden'] and summary['mass_lost']==tally['original_lost']
        (D/'all_rivals.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(report,indent=2))
if __name__=='__main__':
    if not __debug__:raise RuntimeError('Run without -O')
    parser=argparse.ArgumentParser()
    parser.add_argument('--smoke',action='store_true')
    run(8 if parser.parse_args().smoke else None)
