"""Paired image bootstrap across expressions. CPU, separately for each split."""
import argparse,json
from pathlib import Path
import torch,numpy as np
from data87 import read,require,VAL,TEST
from readout82 import iou
from runtime_state78 import atomic_json,json_sha

def vectors(p,t):
    z=iou(p,t).double()
    return torch.stack([z>=.5,z>=.75,z],1).numpy()*100

def intervals(x,ids,draws=5000):
    _,index=np.unique(ids,return_inverse=True)
    counts=np.bincount(index)
    sums=np.stack([np.bincount(index,weights=v) for v in x.T],1)
    rng=np.random.default_rng(87001)
    vals=[]
    for i in range(0,draws,64):
        ix=rng.integers(len(counts),size=(min(draws-i,64),len(counts)))
        vals.append(sums[ix].sum(1)/counts[ix].sum(1)[:,None])
    return dict(pp=x.mean(0).tolist(),ci95=np.percentile(np.concatenate(vals),[2.5,97.5],axis=0).T.tolist())

def scores(root,k,official):
    a=torch.load(root/(('official_' if official else 'select_')+k+'.pt'),weights_only=True,map_location='cpu')
    require(a['id']==json_sha(json.loads((root/'identity.json').read_text())),'inconsistent cache')
    d=a['cache']; t=d['target']
    values={'coarse':vectors(d['pred'],t)}
    values['clip_only']=vectors(a['predictions']['clip_only'],t)
    for mode in ['geometry','edge']:
        values[mode]=np.mean([vectors(a['predictions'][mode+str(seed)],t) for seed in (84001,84002,84003)],0)
    return list(zip(d['row'].tolist(),d['query'].tolist())),values,t
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('annotations')
    p.add_argument('root',type=Path)
    p.add_argument('--reference',type=Path)
    p.add_argument('--official',action='store_true')
    a=p.parse_args()
    db=read(a.annotations)
    result={}
    for k in VAL+TEST if a.official else VAL:
        keys,v,t=scores(a.root,k,a.official)
        ids=[db[k][j]['image_id'] for j,q in keys]
        diff={'edge-clip':v['edge']-v['clip_only'],'edge-coarse':v['edge']-v['coarse'],'edge-geometry':v['edge']-v['geometry']}
        if a.reference:
            keys2,u,t2=scores(a.reference,k,a.official)
            require(keys==keys2 and torch.equal(t,t2),'unpaired evaluation rows')
            diff.update({m+'-reference':v[m]-u[m] for m in ('coarse','edge')})
        result[k]={m:intervals(x,ids) for m,x in diff.items()}
    print(json.dumps(result,indent=2))
