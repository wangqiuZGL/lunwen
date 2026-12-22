"""Paired diagnostic on archived validation predictions only, no model or training."""
from pathlib import Path
from statistics import mean
from collections import defaultdict
import os,sys,json
os.environ['CUDA_VISIBLE_DEVICES']=''
P=Path(__file__).resolve().parent
sys.path.insert(0,str(P/'app'))
from compare96 import VAL,scores,read,torch,np
from geometry95 import overlap,clip
C=P.parent/'20261220-exp95/evidence/C'
R=P/'result'
rgb=read(P/'app/images96.json')
db=read(P.parent/'20261218-full90/app/inputs/instances_nogoogle.json')
ref=read(R/'comparison96.json')['results']
def n(b):return int(b.sum())
def rate(x):return 100*float(x.double().mean())
def calc(epoch):
    packs=[scores(p,epoch)[0] for p in (C,R/'P')]
    allstats={}
    registry={}
    ag=np.zeros((2566,3,5))
    for j,k in enumerate(VAL):
        a,b=[p[k] for p in packs]
        assert all(torch.equal(a[u],b[u]) for u in ('gt','id','row'))
        gt=a['gt']
        rows=[db[k][i] for i in a['row'].tolist()]
        assert a['id'].tolist()==[r['image_id'] for r in rows]
        wh=torch.tensor([[r['width'],r['height']] for r in rows],dtype=torch.double)
        cats=torch.tensor([r['category_id'] for r in rows])
        groups=defaultdict(list)
        for i,r in enumerate(rows):groups[r['image_id']].append(i)
        g=list(map(torch.tensor,groups.values()))
        l=torch.cat([t.repeat_interleave(len(t)) for t in g])
        r=torch.cat([t.repeat(len(t)) for t in g])
        rival=(cats[l]==cats[r])&(overlap(gt[l],gt[r])<.1)
        vals={}
        tags={}
        for name,x in [('C',a),('P',b)]:
            for u,box in [('raw',x['coarse']),('clip',clip(x['coarse'],wh).float()),('final',x['box'])]:
                z=overlap(box,gt)
                hit=z>=.5
                high=z>=.75
                other=torch.zeros_like(hit)
                other[l[rival&(~hit[l])&(overlap(box[l],gt[r])>=.5)]]=True
                key=name+'_'+u
                vals[key]=dict(acc50=rate(hit),acc75=rate(high),miou=rate(z),wrong_same=n(other))
                tags[key]=torch.stack([hit,high,other],1).int()
        change=tags['P_final']-tags['C_final']
        ix=[registry.setdefault(rgb[str(i)],len(registry)) for i in a['id'].tolist()]
        np.add.at(ag[:,j,:3],ix,change.numpy())
        np.add.at(ag[:,j,3],ix,1.)
        np.add.at(ag[:,j,4],ix,(tags['P_clip']-tags['C_clip'])[:,1].numpy())
        lose=(change[:,1]==-1)
        win=(change[:,1]==1)
        area=gt[:,2:].prod(1)
        scale=(448/wh.amax(1))**2*wh.prod(1)/(448**2)
        small=area/scale<.1
        counts=dict(gain75=n(win),loss75=n(lose),small_n=n(small),small_net75=n(change[small,1]),other_net75=n(change[~small,1]),
            small_net50=n(change[small,0]),other_net50=n(change[~small,0]))
        detail={}
        for size_key,m in [('small',small),('larger',~small)]:
            detail[size_key]=dict(n=n(m),contrib75=rate(change[:,1]*m),contrib50=rate(change[:,0]*m))
            for stage in ['clip','final']:
                common=m & tags['C_final'][:,0].bool() & tags['P_final'][:,0].bool()
                sub={}
                for title,data in [('C',a),('P',b)]:
                    f=data['box'] if stage=='final' else clip(data['coarse'],wh).float()
                    z=overlap(f,gt)
                    dist=(f-gt).abs()/gt[:,2:].clamp_min(1e-6).repeat(1,2)
                    sub[title]=dict(acc50=rate(z[m]>=.5),acc75=rate(z[m]>=.75),common=n(common),
                        center_error_pct=rate(dist[common,:2]),size_error_pct=rate(dist[common,2:]))
                detail[size_key][stage]=sub
        allstats[k]=dict(values=vals,counts=counts,area_groups=detail)
    assert len(registry)==2566
    macro={key:{metric:mean(allstats[k]['values'][key][metric] for k in VAL) for metric in ['acc50','acc75','miou']} for key in vals}
    wrong={key:sum(allstats[k]['values'][key]['wrong_same'] for k in VAL) for key in vals}
    count={key:sum(allstats[k]['counts'][key] for k in VAL) for key in counts}
    rng=np.random.default_rng(95001)
    draws=[]
    for _ in range(50):
        z=ag[rng.integers(2566,size=(100,2566))].sum(1)
        draws.extend(100*(z[:,:,[0,1,2,4]]/z[:,:,3:4]).mean(1))
    intervals=dict(zip(['final50','final75','wrong_same_pp','clip75'],np.percentile(draws,[2.5,97.5],axis=0).T.tolist()))
    assert np.allclose(intervals['final50'],ref[str(epoch)]['ci95'])
    print(epoch, 'strict delta', {key:round(macro['P_'+key]['acc75']-macro['C_'+key]['acc75'],4) for key in ['raw','clip','final']},intervals)
    if epoch==10:
        for s in ['small','larger']:
            t=[allstats[k]['area_groups'][s] for k in VAL]
            print(s,'contribution75',mean(v['contrib75'] for v in t))
            for stage in ['clip','final']:
                for model in ['C','P']:
                    print(stage,model,{u:round(mean(v[stage][model][u] for v in t),4) for u in ('acc50','acc75','center_error_pct','size_error_pct')})
        print('small per split delta75',[round(allstats[k]['area_groups']['small']['final']['P']['acc75']-allstats[k]['area_groups']['small']['final']['C']['acc75'],4) for k in VAL])
    return dict(macro=macro,wrong_counts=wrong,counts=count,ci95=intervals,splits=allstats)
result={e:calc(e) for e in (2,6,10)}
(R/'precision96.json').write_text(json.dumps(result,indent=2),encoding='utf8')
