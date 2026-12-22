"""CPU prototype: choose the lowest existing mean margin among training rivals.
Does not change data order or model weights. Nothing in this module loads validation predictions.
"""
from pathlib import Path
import json, sys, torch, random
from collections import defaultdict
from types import SimpleNamespace
from torch.nn import functional as F
D=Path(__file__).resolve().parent
R=D.parent
sys.path.insert(0,str(R/'20261221-exp96/app'))
sys.path.insert(0,str(R/'20261222-exp99-review'))
sys.path.append(str(R.parent/'tmp/syntax-audit-deps'))
from data95 import Corpus,key,mask56,box448
from geometry95 import overlap
from model95 import loss

from hard_pairs import compare_rank

def verify_empty():
    z=torch.randn(4,784,requires_grad=True)
    m=torch.zeros_like(z)
    r,s,*_=compare_rank(z,m,m[:,None],torch.ones(4,1,dtype=torch.bool))
    assert r==s==0 and torch.autograd.grad(s,z)[0].abs().sum()==0

def run():
    torch.set_num_threads(1)
    verify_empty()
    src=R/'20261222-exp99-review'
    report=json.loads((src/'grad_scan.json').read_bytes())
    assert report['images']==512 and not report['smoke']
    folder=R.parent/'tmp'/report['cache']
    c=Corpus(SimpleNamespace(assets=R/'20261218-full90/app',indices=R/'20261220-exp92'))
    edges=defaultdict(list)
    for group in c.links['pilot'].values():
        for a,b in group:
            edges[a].append(b)
            edges[b].append(a)
    rows=json.loads((R/'20261221-exp98/result/scan_rows.json').read_bytes())['rows']
    rng=random.Random(99005)
    stats=[]
    for start in range(0,len(rows),16):
        packs=[]
        candidates=[]
        gt=[]
        for j in range(start,start+16,4):
            image=rows[j][0]
            item=torch.load(folder/f'{image}.pt',weights_only=True,map_location='cpu')
            assert item['sha']==report['sha'] and item['id']==image
            assert item['pairs']==[(a[1],a[2]) for a in rows[j:j+4]]
            packs.append(item)
            keys=[key(c.train[i]) for i,q in item['pairs']]
            cache={}
            for i,k in enumerate(keys):
                orig=keys[i^2]
                assert orig in edges[k]
                rivals=[orig]+sorted(set(edges[k])-{orig})
                for other in rivals:
                    if other not in cache:
                        t=c.train[c.alias[other][0][0]]
                        assert key(t)==other and other[0]==image
                        cache[other]=F.avg_pool2d(mask56(t)[None,None],2).flatten()
                candidates.append(torch.stack([cache[o] for o in rivals]))
                gt.append(box448(c.train[item['pairs'][i][0]]))
        def block(n):return torch.cat([p[n] for p in packs])
        z=block('z').requires_grad_(True)
        m=block('mask')
        gt=torch.stack(gt)
        padded=torch.nn.utils.rnn.pad_sequence(candidates,batch_first=True)
        avail=torch.arange(padded.shape[1])[None,:]<torch.tensor(list(map(len,candidates)))[:,None]
        old,new,before,after,ok=compare_rank(z,m,padded,avail)
        # Match the original reported rank term. Dummy valid weights don't enter the rank.
        _,terms=loss(([block('coarse')]*4,block('final'),z),
                     dict(mask=m,valid=torch.ones_like(m),gt=gt,count=len(m)),'C')
        assert torch.allclose(old,terms[0],atol=1.e-7,rtol=1.e-6)
        same,ctrl,*_=compare_rank(z,m,padded[:,:1],avail[:,:1])
        assert torch.equal(old,same) and torch.equal(old,ctrl)
        assert (after[ok]<=before[ok]).all()
        g,h,w=[torch.autograd.grad(.25*f,z,retain_graph=True)[0] for f in (old,new,ctrl)]
        assert torch.equal(g,w) and torch.isfinite(h).all()
        # Shuffle only padding contents. Availability must keep these cells out of the objective.
        padded_alt=padded.clone()
        padded_alt[~avail]=rng.random()
        assert torch.equal(new,compare_rank(z,m,padded_alt,avail)[1])
        stats.append(torch.stack([before.detach(),after.detach(),ok,overlap(block('final'),gt)<.5,
                           (h-g).square().sum(1),g.square().sum(1),h.square().sum(1)],1))
    orig,hard,live,fail,energy,base,total=torch.cat(stats).T
    live,fail=live.bool(),fail.bool()
    newly=(orig>=1)&(hard<1)&live
    assert len(orig)==2048 and live.sum()==2044 and fail.sum()==118
    assert energy.sum()>0 and not energy[~live].any()
    def share(mask):return float(energy[mask].sum()/energy.sum())
    result=dict(images=512,rows=len(orig),updates=0,valid=int(live.sum()),
                original_weak=int(((orig<1)&live).sum()),hard_weak=int(((hard<1)&live).sum()),
                newly_weak=int(newly.sum()),newly_weak_misses=int((newly&fail).sum()),
                changed_choice=int(((hard<orig)&live).sum()),grad_change_on_misses=share(fail),
                grad_change_on_newly_weak=share(newly),grad_change_max_row=float(energy.max()/energy.sum()),
                change_norm_over_old=float((energy.sum()/base.sum()).sqrt()),
                hard_norm_over_old=float((total.sum()/base.sum()).sqrt()))
    verification=json.loads((D/'all_rivals.json').read_bytes())['rows']
    for a,b in [('original_weak','original_weak'),('hard_weak','any_weak'),('newly_weak','extra_weak'),('newly_weak_misses','extra_weak_miss')]:
        assert result[a]==verification[b]
    print(result)
    (D/'hard_rank.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
if __name__=='__main__':
    run()
