"""A single two-map selection rule fixed before reading success counts. Only cleaned val."""
import replay as v
from replay import torch, r, D, json, np, iou, load
torch.set_num_threads(2)
def support(z,box):
    n=round(z.shape[1]**.5)
    assert z.shape[1]==n*n
    i=torch.arange(n)
    lo=(box[:,:2]-box[:,2:]/2)*n
    hi=(box[:,:2]+box[:,2:]/2)*n
    dx,dy=(torch.minimum(hi[:,:,None],i+1)-torch.maximum(lo[:,:,None],i)).clamp_min(0).unbind(1)
    frac=(dy[:,:,None]*dx[:,None,:]).flatten(1)
    # Both candidates share the same denominator term for total map foreground.
    pr=z.sigmoid()
    return 2*(pr*frac).sum(1)/(frac.sum(1)+pr.sum(1)).clamp_min(1.e-8)
def decide(base, candidate, offset, z1, z2):
    old=base.clone()
    old[:,:2]+=offset
    new=candidate.clone()
    new[:,:2]-=offset
    separate=iou(old,candidate)<.1
    map1=support(z1,new)>support(z1,base)
    map2=support(z2,candidate)>support(z2,old)
    return separate&map1&map2,separate&map1
res={}
for seed in [84001,84002,84003]:
    boot=np.zeros((2566,3,3))
    splits={}
    for j,k in enumerate(v.splits):
        y=load(v.root91/('select_'+k+'.pt'))
        a=y['cache']
        w=load(r/('20261221-exp98/result/'+k+'.pt'))
        x=v.packs['P'][k]
        assert torch.equal(a['wh'],w['wh'])
        assert all(torch.equal(x[f],w[f]) for f in ('gt','id','row'))
        assert torch.equal(x['box'],w['PPP'])
        offset=v.pad(a['wh'],448)-v.pad(a['wh'],384)
        base=y['predictions']['edge'+str(seed)]
        flag,ctrl=decide(base,x['box'],offset,a['scores'].float()*a['scale']+a['bias'],w['zP'])
        b=iou(base,a['target'])
        p=iou(x['box'],x['gt'])
        fail=(p>=.5).int()-(b>=.5).int()
        delta=flag*fail
        strict=flag*((p>=.75).int()-(b>=.75).int())
        splits[k]=dict(swaps=int(flag.sum()),fixed=int((delta>0).sum()),hurt=int((delta<0).sum()),
                       change=100*float(delta.double().mean()),strict=100*float(strict.double().mean()),
                       map1_only=100*float((ctrl*fail).double().mean()))
        ix=[v.groups[v.rgb[str(i)]] for i in x['id'].tolist()]
        for t,z in enumerate([delta,strict,torch.ones_like(delta)]):np.add.at(boot[:,j,t],ix,z.numpy())
    rng=np.random.default_rng(99001)
    out=[]
    for _ in range(50):
        freq=rng.multinomial(len(v.groups),[1/len(v.groups)]*len(v.groups),size=100)
        draws=(freq@boot.reshape(len(v.groups),-1)).reshape(100,3,3)
        out.append(100*(draws[:,:,:2]/draws[:,:,2:]).mean(1))
    ci=np.quantile(np.vstack(out),[.025,.975],axis=0)
    res[seed]=dict(splits=splits,ci50=ci[:,0].tolist(),ci75=ci[:,1].tolist(),macro={t:float(np.mean([s[t] for s in splits.values()])) for t in ['change','strict','map1_only']})
    print(seed,res[seed]['macro'],res[seed]['ci50'])
(D/'map_gate.json').write_text(json.dumps(res,indent=2)+'\n',encoding='utf8')

