"""Exploratory CPU information test: fixed threshold, no new GPU or test reads."""
import argparse,json,math
from pathlib import Path
import torch
import torch.nn.functional as F
from fit_utility29 import prepare,evaluate

p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();torch.set_num_threads(4)

def data(name):
 d=torch.load(a.root/name/'predictions.pt',map_location='cpu',weights_only=True);v=prepare(d);c=torch.load(a.root/name/'visual_cache.pt',map_location='cpu',weights_only=True);ids=c['cache_index']
 r=F.normalize(c['regions'].float(),dim=-1);t=F.normalize(c['text_cls'].float(),dim=-1)
 affinity=(r*t[:,:,None,None,None,:]).sum(-1).flatten(1)
 view=(r[:,0]*r[:,1]).sum(-1).flatten(1)
 proposal=(r[:,:,0]*r[:,:,1]).sum(-1).flatten(1)
 evidence=torch.cat([affinity,view,proposal],1);assert evidence.shape[1]==64
 return v,ids,evidence

v,ids,e=data('roi_train31');m=json.loads((a.root/'roi_train31/manifest.json').read_text());group={g:torch.tensor([r['group']==g for r in m]) for g in ['train','calibration','diagnostic']};fit=group['train'][ids]&v['unresolved'][ids]
g=v['x'][ids];gmu=g[fit].mean(0);gsd=g[fit].std(0).clamp_min(1e-5);gn=(g-gmu)/gsd
gen=torch.Generator().manual_seed(20261202);w=torch.randn(17,64,generator=gen)/math.sqrt(17);b=torch.rand(64,generator=gen)*2*math.pi
x={'ridge17':g,'geometry_rff81':torch.cat([g,torch.cos(gn@w+b)],1),'visual81':torch.cat([g,e],1)}
models={};scores={}
for name,z in x.items():
 mu=z[fit].mean(0);sd=z[fit].std(0).clamp_min(1e-5);z=torch.cat([torch.ones(len(ids),1),(z-mu)/sd],1).double();penalty=torch.eye(z.shape[1],dtype=z.dtype)*10;penalty[0,0]=0
 weight=torch.linalg.solve(z[fit].T@z[fit]+penalty,z[fit].T@v['y'][ids[fit]].double());models[name]=dict(mu=mu.tolist(),sd=sd.tolist(),weight=weight.tolist());s=torch.zeros(len(v['x']));s[ids]=(z@weight).float();scores[name]=s
a.output.mkdir(exist_ok=False);(a.output/'locked_models.json').write_text(json.dumps(dict(models=models,threshold=.2,ridge_lambda=10,rff_seed=20261202),indent=2))
report=dict(protocol='New exploratory feature-family test after unsuccessful neural pilot; fixed threshold0.2 for all, no calibration threshold search. No renewed formal risk guarantee claimed.',results={})
for groupname in ['calibration','diagnostic']:
 mask=group[groupname];vv={k:x[mask] for k,x in v.items()};report['results'][groupname]={name:evaluate(vv,s[mask],.2) for name,s in scores.items()}
vv,vids,ve=data('roi_val31');vg=vv['x'][vids];vgn=(vg-gmu)/gsd;vx={'ridge17':vg,'geometry_rff81':torch.cat([vg,torch.cos(vgn@w+b)],1),'visual81':torch.cat([vg,ve],1)};report['results']['full_val']={}
for name,z in vx.items():
 mm=models[name];z=torch.cat([torch.ones(len(vids),1),(z-torch.tensor(mm['mu']))/torch.tensor(mm['sd'])],1).double();s=torch.zeros(len(vv['x']));s[vids]=(z@torch.tensor(mm['weight'],dtype=torch.double)).float();report['results']['full_val'][name]=evaluate(vv,s,.2)
(a.output/'results.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
