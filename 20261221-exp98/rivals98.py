"""Strata fixed from evaluation annotations, not predictions. Only analysis; no labels used in inference."""
from auditpaths98 import *
from collections import defaultdict
import itertools
extra=H.parent/'20261220-exp95/evidence'
folders={'95A':extra/'A','95C':extra/'C','96P':dirs[0],'97R':dirs[1]}
wh={k:torch.tensor(w,dtype=torch.double) for k,w in whs.items()}
def calc(e):
    outputs={n:scores(f,e)[0] for n,f in folders.items()}
    reg={}
    allstats={}
    for j,k in enumerate(VAL):
        x=outputs['96P'][k]
        g=x['gt']
        groups=defaultdict(list)
        for i,image in enumerate(x['id'].tolist()):groups[image,cats[k][i]].append(i)
        idx=list(map(torch.tensor,groups.values()))
        l=torch.cat([v.repeat_interleave(len(v)) for v in idx])
        r=torch.cat([v.repeat(len(v)) for v in idx])
        ok=overlap(g[l],g[r])<.1
        l,r=l[ok],r[ok]
        rival=torch.zeros(len(g),dtype=torch.bool)
        rival[l]=True
        ix=[reg.setdefault(rgb[str(i)],len(reg)) for i in x['id'].tolist()]
        small=g[:,2:].prod(1)*wh[k].amax(1).square()/wh[k].prod(1)<.1
        masks={'rival':rival,'other':~rival,'rival_small':rival&small,'rival_large':rival&~small}
        z={}
        for name,p in outputs.items():
            obj=p[k]
            assert all(torch.equal(obj[i],x[i]) for i in ('gt','id','row'))
            c=clip(obj['coarse'],wh[k]).float()
            f=obj['box']
            a=overlap(c,g)
            b=overlap(f,g)
            old=a>=.5
            hit=b>=.5
            def flag(box):
                result=torch.zeros_like(rival)
                result[l[overlap(box[l],g[r])>=.5]]=True
                return result
            wrong=flag(f)&~hit
            z[name]=dict(before=old,hit=hit,rescue=(~old)&hit,broken=old&~hit,
                    net=hit.int()-old.int(),wrong=wrong,miss_else=(~hit)&(~wrong),
                    before_wrong=flag(c)&~old,near=(a>=.4)&(a<.5),just_hit=(a>=.5)&(a<.6),
                    high=b>=.75,miou=b)
        if j==0:
            fields=list(z['96P'])
            dims=(2566,3,len(masks),1+len(fields)*len(z))
            full=np.zeros(dims)
        for h,(name,mask) in enumerate(masks.items()):
            aa=torch.stack([mask]+[m*mask for scores0 in z.values() for m in scores0.values()],1).double().numpy()
            np.add.at(full[:,j,h,:],ix,aa)
    assert len(reg)==len(full)==2566
    data={}
    for m,v in zip(masks,full.transpose(2,0,1,3)):
        ag=v.sum(0)
        groups=ag[:,0]
        obs=ag[:,1:].reshape(3,len(folders),len(fields))
        sums=obs.sum(0)
        macro=(obs/groups[:,None,None]).mean(0)*100
        stats=dict(n=groups.astype(int).tolist(),
             counts={k:dict(zip(fields,ar.tolist())) for k,ar in zip(folders,sums)},
             macro={k:dict(zip(fields,ar.tolist())) for k,ar in zip(folders,macro)})
        data[m]=stats
    # Shared cluster resampling across sets and arms, both change within cohort and
    # contribution to the original all-validation rate (same macro denominators).
    rng=np.random.default_rng(95001)
    keys=['before','hit','net','wrong','miss_else','rescue','broken']
    m=full[:,:,:2,0]
    v=full[:,:,:2,1:].reshape(2566,3,2,len(folders),len(fields))
    delta=(v[:,:,:,3]-v[:,:,:,2])[...,[fields.index(k) for k in keys]]
    stack=np.concatenate([m[...,None],delta],-1)
    def metrics(x):
        ds=x[...,1:]
        within=(ds/x[...,:1]).mean(1)*100
        contrib=(ds/x[...,:1].sum(2,keepdims=True)).mean(1)*100
        return np.concatenate([within,(within[:,0]-within[:,1])[:,None],contrib],1)
    obs=metrics(stack.sum(0,keepdims=True))[0]
    draws=[]
    for i in range(50):
        freq=np.stack([np.bincount(ix,minlength=2566) for ix in rng.integers(2566,size=(100,2566))])
        draws.append(metrics((freq@stack.reshape(2566,-1)).reshape(100,*stack.shape[1:])))
    ci=np.percentile(np.concatenate(draws),[2.5,97.5],axis=0)
    data['delta']={k:{name:[obs[j,h],*ci[:,j,h].tolist()] for h,name in enumerate(keys)}
                   for j,k in enumerate(('rival','other','interaction','rival_contrib','other_contrib'))}
    assert abs(sum(data['delta'][i]['hit'][0] for i in ('rival_contrib','other_contrib'))-orig[str(e)]['delta']['acc50'])<1e-7
    return data
out={e:calc(e) for e in (2,6,10)}
(H/'rivals98.json').write_text(json.dumps(out,indent=2,allow_nan=False))
for e,r in out.items():
    for group in ['rival','other','interaction','rival_contrib','other_contrib']:
        print(e,group,*[metric+' '+str(np.round(r['delta'][group][metric],3)) for metric in ('net','hit','wrong')])
