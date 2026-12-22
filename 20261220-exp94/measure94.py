"""Reproducible validation metrics and RGB-paired intervals for the pilot."""
from decode94 import *
from evaluate93 import wrong,REF,sha
from data93 import checked
import numpy as np
from statistics import mean

def consensus(boxes):
    # [N,3,4]. Prefer a mutually consistent pair; on triplet conflict keep original.
    pair=overlap(boxes[:,:,None],boxes[:,None,:])
    agree=pair>=.5
    central=pair.sum(2).argmax(1)
    weights=agree[torch.arange(len(boxes)),central].float()
    pooled=(weights[:,:,None]*boxes).sum(1)/weights.sum(1,keepdim=True)
    return torch.where((weights.sum(1)>=2)[:,None],pooled,boxes[:,0])

def interval(diff,ix,n,loops):
    agg=np.zeros((n,3,2))
    for j,k in enumerate(VAL):
        np.add.at(agg[:,j,0],ix[k],diff[k].numpy())
        np.add.at(agg[:,j,1],ix[k],1)
    rng=np.random.default_rng(94000)
    z=[]
    for s in range(0,loops,100):
        x=agg[rng.integers(n,size=(min(loops-s,100),n))].sum(1)
        z.extend(100*(x[:,:,0]/x[:,:,1]).mean(1))
    return np.percentile(z,[2.5,97.5]).tolist()

def assemble(k,part,views):
    which=[0,1] if part==2 else [part]
    packs=[]
    src=cfg.base/('select_'+k+'.pt')
    assert sha(src)==REF[k]
    ref=read_weights(src)
    idx={int(j):i for i,j in enumerate(ref['cache']['row'])}
    for p in which:
        d=read_weights(HERE/f'screen_{p}_{k}.pt')
        ids=torch.tensor([idx[int(j)] for j in d['row']])
        assert torch.allclose(d['gt'],ref['cache']['target'][ids],atol=1e-6)
        d['91']=ref['predictions']['edge84001'][ids]
        d['coarse91']=ref['cache']['pred'][ids]
        if views:
            v=read_weights(cache/f'views{p}_{k}.pt')
            assert torch.equal(v['row'],d['row'])
            d['368']=v['368'][:,:4]
            d['448']=v['448'][:,:4]
            boxes=torch.stack([d['91'],d['368'],d['448']],1)
            d['mean3']=boxes.mean(1)
            d['consensus3']=consensus(boxes)
        packs.append(d)
    d={key:torch.cat([v[key] for v in packs]) for key in packs[0]}
    assert len(torch.unique(d['row']))==len(d['row'])
    if part==2:assert len(d['row'])==len(idx)
    return d

def report(part,views=True):
    rgb=checked(cfg.assets/'checks/rgb.json')
    reg,ix,rows,diff={},{},{},defaultdict(dict)
    for k in VAL:
        d=assemble(k,part,views)
        by_id=defaultdict(list)
        ix[k]=[]
        for i,s in enumerate(d['id'].tolist()):
            by_id[s].append(i)
            group=rgb[str(s)]
            if part!=2:assert splitid(group)==part
            ix[k].append(reg.setdefault(group,len(reg)))
        gt=d['gt']
        before=overlap(d['91'],gt)>=.5
        m=wrong(d['coarse91'],gt,by_id)&~before
        oldwrong=wrong(d['91'],gt,by_id)
        rows[k]={}
        for key,t in d.items():
            if key in ('id','row','gt'):continue
            assert torch.isfinite(t).all()
            z=overlap(t,gt)
            ok=z>=.5
            delta=ok.int()-before.int()
            diff[key][k]=delta
            rows[k][key]=dict(n=len(gt),a50=float(ok.double().mean()*100),a75=float((z>=.75).double().mean()*100),
                miou=float(z.double().mean()*100),fixed=int((delta==1).sum()),harm=int((delta==-1).sum()),
                oldwrong=int(m.sum()),recover_wrong=int((m&ok).sum()),
                new_wrong=int((wrong(t,gt,by_id)&~oldwrong).sum()))
    macro={}
    for key in rows[VAL[0]]:
        macro[key]={name:mean(v[key][name] for v in rows.values()) for name in ('a50','a75','miou')}
        macro[key].update({name:sum(v[key][name] for v in rows.values()) for name in
                           ('n','fixed','harm','oldwrong','recover_wrong','new_wrong')})
        macro[key]['gain']=macro[key]['a50']-macro['91']['a50'] if '91' in macro else macro[key]['a50']-mean(v['91']['a50'] for v in rows.values())
        if key in ('C','B','consensus3','mean3'):
            macro[key]['ci']=interval(diff[key],ix,len(reg),10000 if part else 2000)
        print(key,[round(macro[key][name],4) for name in ('a50','a75','miou','gain')],macro[key].get('ci',''))
    comps={}
    pairs=[('C','B'),('C','A_recomputed'),('B','A_recomputed')]
    if views:pairs.append(('consensus3','mean3'))
    for left,right in pairs:
        comps[left+'-'+right]=dict(gain=macro[left]['a50']-macro[right]['a50'],
            ci=interval({k:diff[left][k]-diff[right][k] for k in VAL},ix,len(reg),10000 if part else 2000))
    dest=HERE/('measure%d_%s.json'%(part,'views' if views else 'head'))
    dest.write_text(json.dumps(dict(part=part,images=len(reg),macro=macro,comparisons=comps,splits=rows),indent=2))

if __name__=='__main__':
    torch.set_num_threads(3)
    report(int(sys.argv[1]),sys.argv[2]=='views')
