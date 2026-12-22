"""CPU integration with the real 512-image training scan, no learned updates."""
from pathlib import Path
from types import SimpleNamespace
import json,sys,torch
D=Path(__file__).resolve().parent
R=D.parent
UP=R/'20261222-exp99-review'
sys.path.insert(0,str(UP))
sys.path.append(str(R.parent/'tmp/syntax-audit-deps'))
from pilot99 import objective,Corpus,Samples,VAL,read,source_lock
from hard_pairs import HardSamples,attach_rivals,compare_rank
from torch.utils.data import DataLoader

def check():
    torch.set_num_threads(1)
    c=Corpus(SimpleNamespace(assets=R/'20261218-full90/app',indices=R/'20261220-exp92'))
    plan=read(UP/'protocol99.json')
    assert len({source_lock(k,plan) for k in ('mass','rank','reference','hard')})==4
    info=read(UP/'grad_scan.json')
    paths=R.parent/'tmp'
    scan=read(R/'20261221-exp98/result/scan_rows.json')['rows']
    spec=[(j,q,True) for i,j,q,*_ in scan]
    cache=paths/info['cache']
    root=paths/'scan99-images'
    d=HardSamples(c,root,spec=spec)
    val=HardSamples(c,root,split=VAL[0])
    assert not val.training and not hasattr(val,'links') and not hasattr(val,'cache')
    assert len(val)==plan['val_sizes'][VAL[0]]
    before=after=diff=0
    for bno,b in enumerate(DataLoader(d,batch_size=16,num_workers=0)):
        assert b['paired'].all() and b['available'][:,0].all()
        packs=[torch.load(cache/f'{i}.pt',map_location='cpu',weights_only=True) for i in b['id'][::4].tolist()]
        assert all(v['sha']==info['sha'] for v in packs)
        def block(k):return torch.cat([p[k] for p in packs])
        assert torch.equal(b['mask'],block('mask')) and torch.equal(b['wh'],block('wh'))
        assert list(zip(b['row'].tolist(),b['query'].tolist()))==sum([p['pairs'] for p in packs],[])
        batch=attach_rivals(dict(b,count=16),b)
        z=block('z').requires_grad_(True)
        out=([block('coarse')],block('final'),z)
        u,terms=objective('reference',out,batch,'P')
        v,extra=objective('hard',out,batch,'P')
        r,s,m,n,valid=compare_rank(z,b['mask'],batch['rivals'],batch['available'])
        assert torch.equal(terms,extra) and torch.allclose(r,terms[0])
        assert torch.allclose(v-u,.25*(s-r),atol=2.e-6)
        baseline=dict(batch,rivals=batch['rivals'][:,:1],available=batch['available'][:,:1])
        q=objective('hard',out,baseline,'P')[0]
        assert torch.equal(u,q)
        g,h,ctrl=[torch.autograd.grad(t,z,retain_graph=True)[0] for t in (u,v,q)]
        assert torch.allclose(g,ctrl,atol=1.e-7,rtol=1.e-6) and torch.isfinite(h).all()
        assert torch.equal(g[~valid],h[~valid])
        before+=int(((m<1)&valid).sum())
        after+=int(((n<1)&valid).sum())
        diff+=int(((n<m)&valid).sum())
    assert (before,after,diff)==(52,70,383)
    # Construct a mixed batch using scan rows again as unpaired entries.
    sample=spec[:16]+[(j,q,False) for j,q,_ in spec[16:32]]
    normal=Samples(c,root,spec=sample)
    mixed=HardSamples(c,root,spec=sample)
    b=next(iter(DataLoader(mixed,batch_size=32,num_workers=0)))
    orig=next(iter(DataLoader(normal,batch_size=32,num_workers=0)))
    for k,y in orig.items():
        assert torch.equal(y,b[k]) if isinstance(y,torch.Tensor) else y==b[k]
    assert not b['available'][16:].any() and not b['rivals'][16:].any()
    batch=attach_rivals(dict(b,count=16),b)
    z=torch.randn(32,784,requires_grad=True)
    out=([b['gt']],b['gt'],z)
    a=objective('reference',out,batch,'P')[0]
    v=objective('hard',out,batch,'P')[0]
    ga,gh=[torch.autograd.grad(t,z,retain_graph=True)[0] for t in (a,v)]
    assert torch.equal(ga[16:],gh[16:])
    assert torch.equal(objective('hard',out,dict(batch,count=0),'P')[0],objective('reference',out,dict(batch,count=0),'P')[0])
    result=dict(rows=len(d),batches=bno+1,mixed_batch=32,paired=16,max_candidates=d.width,
                weak_before=before,weak_after=after,changed_choice=diff,updates=0,device='cpu',
                fallback_matches=True,unchanged_unpaired=True,validation_has_no_rivals=True)
    (D/'hard_batch.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(result)
if __name__=='__main__':
    check()
