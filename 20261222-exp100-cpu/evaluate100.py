"""Frozen predictions and paired evaluation. Only the three cleaned validation splits."""
from fit100 import D,R,sha,read,load,get_source,inputs,correct,Head,features,torch,SEEDS,STORE,VAL,box448,overlap,json
import numpy as np
def restore():
    info=read(D/'fit.json')
    assert all(sha(D/k)==v for k,v in info['files'].items())
    models={}
    for record in info['runs']:
        arm=record['arm']
        seed=record['seed']
        path=STORE/f'{arm}-{seed}.pt'
        assert sha(path)==record['sha256']
        w=load(path)
        assert (w['arm'],w['seed'])==(arm,seed)
        net=Head(len(w['mu']))
        net.load_state_dict(w['net'])
        models[arm,seed]=(net.eval(),w['mu'],w['std'])
    assert set(models)=={(k,s) for k in ('geometry','distribution') for s in SEEDS}
    return models

def predict(b,c,z,wh,models):
    g,d=features(b,c,wh,z)
    out={}
    for (arm,seed),(net,mu,std) in models.items():
        x=inputs(g,d,arm)
        p=correct(b,wh,net(((x-mu)/std).clamp(-5,5)))
        assert p.shape==b.shape and torch.isfinite(p).all()
        out[arm,seed]=p
    return out

def metric(box,gt):
    s=overlap(box,gt)
    return torch.stack([(s>=.5).float(),(s>=.75).float(),s],1).double()
def group_ci(agg,seed):
    rng=np.random.default_rng(seed)
    out=[]
    for _ in range(50):
        freq=rng.multinomial(len(agg),[1/len(agg)]*len(agg),size=100)
        val=(freq@agg.reshape(len(agg),-1)).reshape(100,3,-1)
        out.append(100*(val[:,:,1:]/val[:,:,:1]).mean(1))
    return np.quantile(np.concatenate(out),[.025,.975],axis=0).T.tolist()
def evaluate(tag,models,data):
    db,idx,rgb=data
    source=R/('20261221-exp96/result/P' if tag=='P' else '20261221-exp97/result/R')
    reference=load(source/'val10.pt')
    base_scores=read(source/'val10.json')
    agg=np.zeros((2566,3,10))
    groups={}
    splits={}
    for j,k in enumerate(VAL):
        pack=load(R/'20261221-exp98/result'/f'{k}.pt')
        assert pack['row'].tolist()==idx[k]
        t=[db[k][q] for q in idx[k]]
        assert pack['id'].tolist()==[v['image_id'] for v in t]
        assert pack['wh'].tolist()==[[v['width'],v['height']] for v in t]
        for n in ['gt','id','row']:assert torch.equal(pack[n],reference[k][n])
        gt=pack['gt']
        assert torch.equal(gt,torch.stack([box448(v) for v in t]))
        b=pack[tag*3]
        assert torch.equal(b,reference[k]['box'])
        z=pack['z'+tag].float()
        c=pack['c'+tag]
        wh=pack['wh']
        by=metric(b,gt)
        assert abs(100*by[:,0].mean().item()-base_scores['splits'][k]['acc50'])<1e-6
        scores={key:[] for key in models}
        for a in range(0,len(gt),512):
            v=slice(a,a+512)
            pred=predict(b[v],c[v],z[v],wh[v],models)
            for key,p in pred.items():scores[key].append(metric(p,gt[v]))
        stats=dict(rows=len(gt),base=(100*by.mean(0)).tolist())
        cell={}
        for arm in ('geometry','distribution'):
            a=torch.stack([torch.cat(scores[arm,seed]) for seed in SEEDS])
            fixed=(a[:,:,0]>by[None,:,0]).sum(1)
            hurt=(a[:,:,0]<by[None,:,0]).sum(1)
            assert torch.equal((a[:,:,0]-by[None,:,0]).sum(1).long(),fixed-hurt)
            cell[arm]=a.mean(0)
            stats[arm]=dict(score=(100*a.mean((0,1))).tolist(),seeds=(100*a.mean(1)).tolist(),
                           fixed=fixed.tolist(),hurt=hurt.tolist(),
                           oracle50=100*torch.maximum(a[:,:,0],by[None,:,0]).mean().item())
        splits[k]=stats
        ix=[groups.setdefault(rgb[str(i)],len(groups)) for i in pack['id'].tolist()]
        p,q=cell['distribution'],cell['geometry']
        np.add.at(agg[:,j,:],ix,torch.cat([torch.ones_like(by[:,:1]),p-by,q-by,p-q],1).numpy())
    assert len(groups)==2566
    base=np.mean([x['base'] for x in splits.values()],axis=0)
    absolute={k:np.mean([x[k]['score'] for x in splits.values()],axis=0) for k in cell}
    effect={'distribution_minus_base':absolute['distribution']-base,
            'geometry_minus_base':absolute['geometry']-base,
            'distribution_minus_geometry':absolute['distribution']-absolute['geometry']}
    ci=group_ci(agg,100004)
    result=dict(groups=len(groups),base=base.tolist(),splits=splits)
    for arm,values in absolute.items():
        result[arm]=dict(score=values.tolist(),seeds=np.mean([x[arm]['seeds'] for x in splits.values()],0).tolist(),
                         fixed=np.sum([x[arm]['fixed'] for x in splits.values()],0).tolist(),
                         hurt=np.sum([x[arm]['hurt'] for x in splits.values()],0).tolist(),
                         oracle50=np.mean([x[arm]['oracle50'] for x in splits.values()]).item())
    for i,(k,d) in enumerate(effect.items()):
        result[k]=dict(delta=d.tolist(),ci95=ci[3*i:3*i+3])
    print(tag,base,absolute,result['distribution_minus_base'],flush=True)
    return result
@torch.no_grad()
def main():
    torch.set_num_threads(1)
    data=get_source()
    heads=restore()
    res={tag:evaluate(tag,heads,data) for tag in ['P','R']}
    main=res['P']['distribution_minus_base']
    res['criteria']={'acc50':main['delta'][0]>=.5,'lower':main['ci95'][0][0]>0,
        'acc75':main['delta'][1]>=-.2,'geometry':res['P']['distribution_minus_geometry']['delta'][0]>0,
        'transfer':res['R']['distribution_minus_base']['delta'][0]>0}
    res['advance']=all(res['criteria'].values())
    res['fields']=['acc50','acc75','miou']
    res['hashes']={n:sha(D/n) for n in ('fit.json','evaluate100.py')}
    (D/'evaluation.json').write_text(json.dumps(res,indent=2)+'\n')
    print(res['criteria'])
if __name__=='__main__':main()
