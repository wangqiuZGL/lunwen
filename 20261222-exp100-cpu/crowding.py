"""Paired, clustered, no fit. Attribute changes in archived pilots by annotation strata."""
from fit100 import R,D,load,read,torch,VAL,overlap,box448,get_source,json,sha
import numpy as np
from collections import defaultdict
sysroot=R/'20261222-exp99-followup'
import sys
sys.path.insert(0,str(sysroot))
from shared_errors import rival_indices
DIRS={'A':R/'20261220-exp95/evidence/A','C':R/'20261220-exp95/evidence/C',
      'P':R/'20261221-exp96/result/P','R':R/'20261221-exp97/result/R'}
PAIRS=[('A','C'),('C','P'),('P','R')]
STRATA=['zero','one','many']
METRICS=['acc50','acc75','wrong','other_miss','coarse_hit']
from geometry95 import clip

def measure(x,g,wh,a,b):
    hit=overlap(x['box'],g)
    coarse=overlap(clip(x['coarse'],wh.double()).float(),g)
    found=torch.zeros(len(g),dtype=torch.bool)
    found[a[overlap(x['box'][a],g[b])>=.5]]=True
    return torch.stack([hit>=.5,hit>=.75,(hit<.5)&found,(hit<.5)&~found,coarse>=.5],1).numpy().astype(float)

def group(data):
    db,idx,rgb=data
    parts={}
    registry={}
    for k in VAL:
        rows=[db[k][j] for j in idx[k]]
        gt=torch.stack([box448(t) for t in rows])
        wh=torch.tensor([[t['width'],t['height']] for t in rows])
        ids=[t['image_id'] for t in rows]
        a,b=rival_indices(rows)
        n=torch.bincount(a,minlength=len(gt)).clamp_max(2)
        ix=np.array([registry.setdefault(rgb[str(i)],len(registry)) for i in ids])
        parts[k]=dict(gt=gt,wh=wh,ids=ids,idx=idx[k],a=a,b=b,n=n.numpy(),ix=ix)
    assert len(registry)==2566
    return parts

def effects(arr):
    # Dims: draws x split x stratum x [n, changes ...].
    count=arr[:,:,:,:1]
    diff=arr[:,:,:,1:]
    within=100*(diff/count).mean(1)
    contrib=100*(diff/count.sum(2,keepdims=True)).mean(1)
    other=100*(diff[:,:,:2].sum(2)/count[:,:,:2].sum(2)).mean(1)
    contrast=within[:,2]-other
    return np.concatenate([within,contrib,contrast[:,None,:],contrib.sum(1,keepdims=True)],1)

def ci_for(agg):
    point=effects(agg.sum(0,keepdims=True))[0]
    rng=np.random.default_rng(100005)
    draws=[]
    for _ in range(50):
        freq=rng.multinomial(len(agg),[1/len(agg)]*len(agg),size=100)
        draws.append(effects((freq@agg.reshape(len(agg),-1)).reshape(100,*agg.shape[1:])))
    lo,hi=np.quantile(np.concatenate(draws),[.025,.975],axis=0)
    return {k:dict(zip(METRICS,np.stack([point[j],lo[j],hi[j]],1).tolist())) for j,k in enumerate(
         STRATA+[t+'_contribution' for t in STRATA]+['many_minus_others','overall'])}
def analyze(e,parts):
    schedules=[read(folder/f'train{epoch}.json')['schedule'] for folder in DIRS.values() for epoch in range(1,e+1)]
    assert schedules==read(R/'20261222-exp99-review/protocol99.json')['schedules'][:e]*4
    outputs={k:load(v/f'val{e}.pt') for k,v in DIRS.items()}
    aggregates={a+b:np.zeros((2566,3,3,1+len(METRICS))) for a,b in PAIRS}
    stats={}
    for j,k in enumerate(VAL):
        p=parts[k]
        ix,n=p['ix'],p['n']
        fields={}
        for name,pack in outputs.items():
            x=pack[k]
            assert torch.equal(x['gt'],p['gt']) and x['id'].tolist()==p['ids'] and x['row'].tolist()==p['idx']
            fields[name]=measure(x,p['gt'],p['wh'],p['a'],p['b'])
            score=read(DIRS[name]/f'val{e}.json')['splits'][k]
            assert abs(100*fields[name][:,0].mean()-score['acc50'])<1.e-6
            assert abs(100*fields[name][:,1].mean()-score['acc75'])<1.e-6
        stats[k]={}
        for s,bucket in enumerate(STRATA):
            keep=n==s
            stats[k][bucket]=dict(n=int(keep.sum()),counts={name:dict(zip(METRICS,v[keep].sum(0).astype(int).tolist())) for name,v in fields.items()})
        for a,b in PAIRS:
            delta=fields[b]-fields[a]
            assert np.all(delta[:,0]+delta[:,2]+delta[:,3]==0)
            np.add.at(aggregates[a+b][:,j],(ix,n),np.column_stack([np.ones(len(n)),delta]))
    result={name:ci_for(v) for name,v in aggregates.items()}
    for name in result:
        a,b=name
        metric=lambda t:read(DIRS[t]/f'val{e}.json')['macro']['acc50']
        assert abs(result[name]['overall']['acc50'][0]-(metric(b)-metric(a)))<1.e-6
    result['by_split']=stats
    return result

def main():
    torch.set_num_threads(1)
    parts=group(get_source())
    report={}
    for e in (2,6,10):
        result=analyze(e,parts)
        report[str(e)]=result
        for name in ('AC','CP','PR'):
            sub=result[name]
            print(e,name,[(t,np.round(sub[t]['acc50'],3).tolist()) for t in ('zero','one','many','many_contribution','many_minus_others','overall')],flush=True)
    totals={k:sum(v[k]['n'] for v in result['by_split'].values()) for k in STRATA}
    assert list(totals.values())==[6539,11369,6646]
    macro=sum((p['n']==2).mean() for p in parts.values())/3
    report['multi_fraction_macro']=float(macro)
    report['needed_conditional_for_half_pp']=.5/macro
    report['totals']=totals
    report['script_sha256']=sha(D/'crowding.py')
    (D/'crowding.json').write_text(json.dumps(report,indent=2)+'\n')
if __name__=='__main__':main()
