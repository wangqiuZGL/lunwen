"""Evaluate already locked utility29 policies; no fitting or test reads."""
import argparse,json
from pathlib import Path
import torch
import torch.nn.functional as F
from fit_utility29 import prepare,evaluate
from paired_image_statistics import cluster_bootstrap
from run_spatial_readout_probe import iou_giou

p=argparse.ArgumentParser();p.add_argument('--policies',type=Path,required=True);p.add_argument('--cache',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
torch.set_num_threads(4);locked=json.loads(a.policies.read_text());d=torch.load(a.cache/'long_native21_seed42_predictions.pt',map_location='cpu',weights_only=True);v=prepare(d)
x=(v['x']-torch.tensor(locked['mu']))/torch.tensor(locked['sd']);scores={}
for name,m in locked['models'].items():
    if m['kind']=='ridge':score=torch.cat([torch.ones(len(x),1),x],1).double()@torch.tensor(m['weight'],dtype=torch.double)
    else:
        logits=F.linear(x,torch.tensor(m['weight']),torch.tensor(m['bias']))
        prob=logits.sigmoid() if m['kind']=='unary_logistic' else logits.softmax(-1)
        score=prob[:,1]-prob[:,0] if m['kind']=='unary_logistic' else prob[:,2]-prob[:,0]
    scores[name]=score
for kind in ['unary_logistic','three_class']:scores[kind+'_ensemble']=torch.stack([scores[kind+'_'+str(s)] for s in [42,43,44]]).mean(0)
images=[m['image'] for m in json.loads((a.cache/'manifest.json').read_text())];old=iou_giou(v['base'],v['gt'],evaluation=True)[0];results={}
for name,score in scores.items():
    selected=locked['policies'][name]['selected'];threshold=selected['threshold'] if selected else float('inf')
    results[name]=evaluate(v,score,threshold)
    if name in ['ridge','unary_logistic_ensemble','three_class_ensemble']:
        switch=v['unresolved']&(score>threshold);pred=torch.where(switch[:,None],v['flip'],v['base']);iou=iou_giou(pred,v['gt'],evaluation=True)[0]
        results[name]['acc50_bootstrap']=cluster_bootstrap(((iou>=.5).float()-(old>=.5).float()).numpy(),images)
        results[name]['acc75_bootstrap']=cluster_bootstrap(((iou>=.75).float()-(old>=.75).float()).numpy(),images)
        results[name]['miou_bootstrap']=cluster_bootstrap((iou-old).numpy(),images)
report=dict(results=results,scope='Repeatedly explored complete development val; frozen policies from new train/calibration only, no test reads')
a.output.write_text(json.dumps(report,indent=2));print(json.dumps({k:results[k] for k in ['ridge','unary_logistic_ensemble','three_class_ensemble']},indent=2))
