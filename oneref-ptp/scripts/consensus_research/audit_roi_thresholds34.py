"""One bounded score-scale audit. Frozen heads; original pilot remains intact."""
import argparse,json
from pathlib import Path
import torch
from scipy.stats import beta
from fit_roi32 import Head,inputs
from fit_utility29 import evaluate

p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--heads',type=Path,required=True);p.add_argument('--ridge',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();torch.set_num_threads(4)
lock=json.loads((a.heads/'locked_policies.json').read_text());mu=torch.tensor(lock['mu']);sd=torch.tensor(lock['sd']);ridge=json.loads(a.ridge.read_text());states=torch.load(a.heads/'heads.pt',map_location='cpu',weights_only=True);models={}
for name,state in states.items():m=Head(name.rsplit('_',1)[0]);m.load_state_dict(state);m.eval();models[name]=m
def score_cache(name):
 v,ids,inp=inputs(a.root/name,mu,sd);z=torch.cat([torch.ones(len(v['x']),1),(v['x']-mu)/sd],1).double();scores={'ridge':(z@torch.tensor(ridge['models']['ridge']['weight'],dtype=torch.double)).float()}
 for name,m in models.items():
  with torch.no_grad():
   chunks=[]
   for pos in range(0,len(ids),128):
    r=m(*(x[pos:pos+128] for x in inp));chunks.append(r.sigmoid()[:,1]-r.sigmoid()[:,0] if m.kind=='unary' else r)
   s=torch.zeros(len(v['x']));s[ids]=torch.cat(chunks);scores[name]=s
 for kind in ['geometry','unary','pair']:scores[kind+'_ensemble']=torch.stack([scores[f'{kind}_{s}'] for s in [42,43,44]]).mean(0)
 return v,scores
v,scores=score_cache('roi_train31');manifest=json.loads((a.root/'roi_train31/manifest.json').read_text());groups={g:torch.tensor([m['group']==g for m in manifest]) for g in ['train','calibration','diagnostic']};fit=groups['train']&v['unresolved'];cal=groups['calibration']&v['unresolved'];n=int((cal&v['base_correct']).sum());policies={}
for name,s in scores.items():
 thresholds=[0.,.05,.1,.2]+torch.quantile(s[fit],torch.tensor([.7,.8,.9,.95])).tolist();choices=[]
 for t in thresholds:
  chosen=cal&(s>t);k=int((chosen&v['base_correct']&~v['flip_correct']).sum());upper=1. if k==n else float(beta.ppf(1-.05/104,k+1,n-k))
  choices.append(dict(threshold=t,switches=int(chosen.sum()),net=int(v['y'][chosen].sum()),harm=k,risk_upper=upper))
 eligible=[c for c in choices if c['switches']>=10 and c['net']>0 and c['risk_upper']<=.1];policies[name]=dict(selected=max(eligible,key=lambda c:(c['net'],-c['switches'])) if eligible else None,choices=choices)
a.output.mkdir(exist_ok=False);(a.output/'locked_policies.json').write_text(json.dumps(policies,indent=2))
def assess(v,scores,mask):return {name:evaluate({k:t[mask] for k,t in v.items()},s[mask],policies[name]['selected']['threshold'] if policies[name]['selected'] else float('inf')) for name,s in scores.items()}
diag=assess(v,scores,groups['diagnostic']);vv,ss=score_cache('roi_val31');full=assess(vv,ss,torch.ones(len(vv['x']),dtype=torch.bool));report=dict(diagnostic=diag,full_val=full,scope='Secondary bounded exploration after reviewing original failure; train-only quantile thresholds, all104 choices recalibrated; not independent confirmation or a renewed end-to-end formal guarantee')
(a.output/'results.json').write_text(json.dumps(report,indent=2));print(json.dumps({k:{n:report[k][n] for n in ['ridge','geometry_ensemble','unary_ensemble','pair_ensemble']} for k in ['diagnostic','full_val']},indent=2))
