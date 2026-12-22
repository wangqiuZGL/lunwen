"""Offline diagnosis on aligned cleaned validation only. No tuning or training."""
from pathlib import Path
from collections import defaultdict
import json, sys, hashlib
import torch
import numpy as np
D = Path(__file__).resolve().parent
R = D.parent
sys.path.insert(0, str(R/'20261221-exp96/app'))
from data95 import VAL, checked, box448, raw_iou
from geometry95 import overlap

def read(path):
    return torch.load(path, weights_only=True, map_location='cpu')

def offset(wh, n):
    w = wh.double()
    return (((n - (n*w/w.amax(1, keepdim=True)).round())//2)/n).float()

def rival_indices(rows):
    # One candidate per distinct annotated box within the same split and category.
    groups = defaultdict(dict)
    for j, t in enumerate(rows):
        groups[t['image_id'], t['category_id']].setdefault(tuple(t['bbox']), j)
    a, b = [], []
    for i, t in enumerate(rows):
        for box, j in groups[t['image_id'], t['category_id']].items():
            if raw_iou(t['bbox'], box) < .1:
                a.append(i)
                b.append(j)
    return torch.tensor(a), torch.tensor(b)

def geometry(pred, gt):
    # Virtual boxes are not clipped to the image/canvas. Always use full box areas.
    def reaches(x):
        inter = (torch.minimum(x[:, :2]+x[:, 2:]/2, gt[:, :2]+gt[:, 2:]/2)
                 - torch.maximum(x[:, :2]-x[:, 2:]/2, gt[:, :2]-gt[:, 2:]/2)).clamp_min(0).prod(1)
        union = x[:, 2:].prod(1)+gt[:, 2:].prod(1)-inter
        return inter >= .5*union
    center = reaches(torch.cat([gt[:, :2], pred[:, 2:]], 1))
    size = reaches(torch.cat([pred[:, :2], gt[:, 2:]], 1))
    return dict(center_only=center & ~size, size_only=size & ~center, either=center & size, neither=~center & ~size)

def masks(old, new, gt, rows, coarse):
    good, ok = overlap(old, gt) >= .5, overlap(new, gt) >= .5
    shared = ~good & ~ok
    a,b = rival_indices(rows)
    def scatter(h):
        out = torch.zeros_like(good)
        out[a[h]] = True
        return out
    prev = overlap(old[a],gt[b]) >= .5
    now = overlap(new[a],gt[b]) >= .5
    same = scatter(prev & now)
    left, right = scatter(prev), scatter(now)
    n = torch.bincount(a, minlength=len(gt))
    by_type = dict(same=same, distinct=left & right & ~same, only91=left & ~right,
                   only96=right & ~left, unassigned=~left & ~right)
    assert (torch.stack(list(by_type.values())).sum(0) == 1).all()
    alt = {tag:geometry(pred,gt) for tag,pred in [('91',old),('96',new)]}
    severe = (overlap(old,gt)<.1) & (overlap(new,gt)<.1)
    # Fraction of uniformly drawn single rival boxes that coincide with a shared wrong box.
    uniform = torch.bincount(a[prev & now], minlength=len(gt)).double()/n.clamp_min(1)
    z = dict(all_rows=torch.ones_like(good), miss91=~good, miss96=~ok, shared=shared,
             both_below_01=severe, both_below_01_same=severe & same,
             shared_coarse_hit96=shared & (overlap(coarse,gt)>=.5),
             miss96_rival=~ok & right, miss91_rival=~good & left,
             shared_with_rival=shared & (n>0), same_uniform=shared*uniform,
             shared_multi=shared & (n>=2), same_multi=shared & same & (n>=2))
    for name,h in by_type.items():
        z[name]=shared & h
    for label,h in [('shared',shared), ('unassigned',shared & by_type['unassigned']), ('same',shared & same)]:
        for tag,cells in alt.items():
            for field,v in cells.items():
                z[f'{label}_{tag}_{field}']=h & v
    for tag,h in [('no',n==0),('one',n==1),('many',n>=2)]:
        for field,v in [('rows',z['all_rows']),('miss96',~ok),('shared',shared),('same',shared & same)]:
            z[f'{tag}_{field}']=h & v
    return z

def main():
    torch.set_num_threads(1)
    assets=R/'20261218-full90/app'
    db=checked(assets/'inputs/instances_nogoogle.json')
    idx=checked(assets/'checks/indices.json')
    rgb=checked(assets/'checks/rgb.json')
    p=read(R/'20261221-exp96/result/P/val10.pt')
    heads=['edge84001','edge84002','edge84003']
    out={h:dict(splits={},totals=defaultdict(int)) for h in heads}
    groups={}
    samples=[]
    for k in VAL:
        y=read(R/'20261218-full91/completed'/('select_'+k+'.pt'))
        c=y['cache']
        x=p[k]
        assert x['row'].tolist()==idx[k]==c['row'].tolist()
        rows=[db[k][i] for i in idx[k]]
        assert [t['image_id'] for t in rows]==x['id'].tolist()
        assert torch.equal(x['gt'],torch.stack([box448(t) for t in rows]))
        assert torch.equal(c['wh'],torch.tensor([[t['width'],t['height']] for t in rows]))
        shift=offset(c['wh'],448)-offset(c['wh'],384)
        gt=c['target'].clone()
        gt[:,:2]+=shift
        assert (gt-x['gt']).abs().max()<1.e-6
        gt=x['gt']
        from geometry95 import clip
        coarse=clip(x['coarse'],c['wh'].double()).float()
        ix=[groups.setdefault(rgb[str(t['image_id'])],len(groups)) for t in rows]
        for head in heads:
            orig=y['predictions'][head]
            old=orig.clone()
            old[:,:2]+=shift
            assert torch.equal(overlap(orig,c['target'])>=.5,overlap(old,gt)>=.5)
            flags=masks(old,x['box'],gt,rows,coarse)
            data={t:v.sum().item() for t,v in flags.items()}
            for key,val in data.items():
                out[head]['totals'][key]+=val
            out[head]['splits'][k]=data
            if head==heads[0]:
                fields=['all_rows','shared','same','unassigned','same_multi','same_uniform']
                samples.append((ix,np.stack([flags[f].numpy() for f in fields],axis=1)))
    a=out[heads[0]]['totals']
    assert [a[f] for f in ['all_rows','miss91','miss96','shared','both_below_01']]==[24554,3051,4585,1972,696]
    assert len(groups)==2566
    agg=np.zeros((len(groups),3,len(fields)))
    for j,(ix,data) in enumerate(samples):
        np.add.at(agg[:,j],ix,data)
    rng=np.random.default_rng(99002)
    def ratios(arr):
        return np.stack([(100*arr[:,:,2]/arr[:,:,0]).mean(1),100*arr[:,:,2].sum(1)/arr[:,:,1].sum(1),
                         100*arr[:,:,4].sum(1)/arr[:,:,2].sum(1),100*arr[:,:,5].sum(1)/arr[:,:,2].sum(1)],axis=1)
    dist=[]
    for _ in range(50):
        freq=rng.multinomial(len(groups),[1/len(groups)]*len(groups),size=100)
        dist.append(ratios((freq@agg.reshape(len(groups),-1)).reshape(100,3,len(fields))))
    low,high=np.quantile(np.concatenate(dist),[.025,.975],axis=0)
    point=ratios(agg.sum(axis=0,keepdims=True))[0]
    out['primary_rgb_bootstrap']={k:dict(point=v,ci95=[l,u]) for k,v,l,u in zip(
        ['same_macro_pp','same_pct_shared','multiple_pct_same','uniform_pct_same'],point,low,high)}
    out['updates']=0
    out['script_sha256']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    (D/'shared_errors.json').write_text(json.dumps(out,indent=2)+'\n',encoding='utf-8')
    print(dict(a),out['primary_rgb_bootstrap'])
if __name__=='__main__':
    main()
