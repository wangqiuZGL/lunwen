"""Read-only analysis. Paired bootstrap by image, average model metrics over seeds."""
import torch,json,numpy as np,csv
from pathlib import Path
from readout82 import iou
from consensus82 import clip
torch.set_num_threads(2)
def load(p):return torch.load(p,map_location='cpu',weights_only=True)
results={}
for split in ['val','testA','testB']:
    d=load(split+'.pt')
    t=d['target']
    ref=Path('selected_'+split)
    if not ref.exists():
        ref=Path('../20261212-full-S/completed_actual/training')/ref
    rows=json.loads((ref/'manifest.json').read_text())
    baseline=load(ref/'predictions.pt')
    assert torch.equal(t,baseline['target']) and len(rows)==len(t)
    y=iou(d['pred'],t)
    assert torch.equal(y>=.5,baseline['iou'].flatten()>=.5)
    _,ids=np.unique([r['image'] for r in rows],return_inverse=True)
    n=np.bincount(ids)
    j=np.random.default_rng(85).integers(len(n),size=(5000,len(n)))
    den=n[j].sum(1)
    def ci(d):
        ds=np.bincount(ids,weights=d.numpy())
        return np.percentile(100*ds[j].sum(1)/den,[2.5,97.5]).round(4).tolist()
    def convert(z):
        return torch.stack([(z>=.5).double(),(z>=.75).double(),z.double()],1)
    def diff(a,b):
        delta=a-b
        return dict(pp=(delta.mean(0)*100).tolist(),ci=[ci(delta[:,i]) for i in range(3)])
    preds=load('results/'+split+'_pred.pt')
    z=dict(S=y,clip=iou(clip(d['pred'],d['wh'].double()).float(),t))
    for k,p in preds.items():
        z[k]=iou(p['clipped'],t)
        z[k+'_raw']=iou(p['pred'],t)
    m={k:convert(v) for k,v in z.items()}
    data={}
    for group in ['geometry','edge']:
        for suffix in ['','_raw']:
            m[group+suffix]=torch.stack([m[f'{group}_{s}'+suffix] for s in [84001,84002,84003]]).mean(0)
    for k,v in m.items():
        rec=dict(metrics=(100*v.mean(0)).tolist())
        if k in ['geometry','edge','edge_raw','clip'] or k.startswith('edge_84') and not k.endswith('raw'):
            rec['vs_S']=diff(v,m['S'])
        if k=='edge':
            rec['vs_geo']=diff(v,m['geometry'])
            rec['vs_clip']=diff(v,m['clip'])
        if k.startswith('edge_84') and not k.endswith('raw'):
            rec['vs_geo']=diff(v,m[k.replace('edge','geometry')])
            rec['fixed']=int(((v[:,0]>0)&(m['S'][:,0]==0)).sum())
            rec['lost']=int(((v[:,0]==0)&(m['S'][:,0]>0)).sum())
        data[k]=rec
    print(split,len(rows),'max box error',float((d['pred']-baseline['pred']).abs().max()))
    for k in ['S','clip','geometry','edge_raw','edge']:
        print(k,np.round(data[k]['metrics'],4))
    print('vs_S',data['edge']['vs_S'],'vs_geo',data['edge']['vs_geo'])
    results[split]=data
    with Path(split+'_paired.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['index','image','phrase',*z])
        writer.writerows(zip(range(len(rows)),[r['image'] for r in rows],[r['phrase'] for r in rows],*[p.tolist() for p in z.values()]))
Path('metrics85.json').write_text(json.dumps(results,indent=2))
