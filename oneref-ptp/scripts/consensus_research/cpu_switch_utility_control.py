"""Fixed ridge negative control; train/calibrate by train-image groups only."""
import importlib.util
import json
import random
from pathlib import Path

import torch

from run_spatial_readout_probe import iou_giou
from paired_image_statistics import cluster_bootstrap

torch.set_num_threads(4)
root=Path(__file__).resolve().parents[1]
r=root/'oss-results/layerwise_20261127'
train=torch.load(r/'teacher_train18/predictions.pt',map_location='cpu',weights_only=True)
manifest=json.loads((r/'teacher_train18/manifest.json').read_text())
images=sorted({m['image'] for m in manifest});random.Random(20261201).shuffle(images)
cal_images=set(images[:len(images)//5])
cal=torch.tensor([m['image'] in cal_images for m in manifest])
def unresolved(d):
    a=d['score_advantage']
    return (d['agreement']<.5)&~d['skip']&~((a>.02).all(-1)|(a<-.02).all(-1))
def features(d):
    b,f=d['pred']['original'],d['pred']['flip']
    return torch.cat([b,f,f-b,(f[:,2:].clamp_min(1e-5)/b[:,2:].clamp_min(1e-5)).log(),
                      d['score_advantage'],d['agreement'][:,None]],1).double()
x=features(train);y=((train['iou']['flip']>=.5).float()-(train['iou']['original']>=.5).float()).double()
fit=unresolved(train)&~cal;hold=unresolved(train)&cal
mu=x[fit].mean(0);sd=x[fit].std(0).clamp_min(1e-5)
def design(v):return torch.cat([torch.ones(len(v),1,dtype=v.dtype),(v-mu)/sd],1)
z=design(x);penalty=torch.eye(z.shape[1],dtype=z.dtype)*10;penalty[0,0]=0
w=torch.linalg.solve(z[fit].T@z[fit]+penalty,z[fit].T@y[fit])
scores=z@w
choices=[]
for threshold in [0.,.05,.1,.2]:
    mask=hold&(scores>threshold)
    choices.append(dict(threshold=threshold,switches=int(mask.sum()),
                        corrected=int((mask&(y>0)).sum()),regressed=int((mask&(y<0)).sum()),net=int(y[mask].sum())))
eligible=[v for v in choices if v['switches']>=10 and v['net']>0]
chosen=max(eligible,key=lambda v:(v['net'],-v['switches'])) if eligible else None
report=dict(train_fit_conflicts=int(fit.sum()),train_cal_conflicts=int(hold.sum()),
    train_fit_correctable=int((fit&(y>0)).sum()),train_cal_correctable=int((hold&(y>0)).sum()),
    fixed_ridge_lambda=10,calibration=choices,chosen=chosen,
    scope='Exploratory negative control; no val threshold fitting and no test reads')
if chosen:
    for checkpoint_name in ['original','long_native21_seed42']:
     d=torch.load(r/('long_full_val22/'+checkpoint_name+'_predictions.pt'),map_location='cpu',weights_only=True)
     scores=design(features(d))@w;switch=unresolved(d)&(scores>chosen['threshold'])
     # Preserve the frozen deployed rule outside previously unresolved conflicts.
     pred=d['pred']['both_maps_clipped'].clone()
     spec=importlib.util.spec_from_file_location('clip_rule',root/'code/lunwen-consensus-archive/oneref-ptp/utils/rec_refinement.py')
     rule=importlib.util.module_from_spec(spec);spec.loader.exec_module(rule)
     pred[switch]=rule.clip_boxes(d['pred']['flip'],d['image_bounds'])[switch]
     iou=iou_giou(pred,d['target'],evaluation=True)[0];base=d['iou']['both_maps_clipped']
     images_val=[m['image'] for m in json.loads((r/'long_full_val22/manifest.json').read_text())]
     report.setdefault('complete_development_val',{})[checkpoint_name]=dict(switches=int(switch.sum()),acc50=float((iou>=.5).float().mean()*100),
        acc75=float((iou>=.75).float().mean()*100),box_miou=float(iou.mean()*100),
        corrected=int(((iou>=.5)&(base<.5)).sum()),regressed=int(((iou<.5)&(base>=.5)).sum()),
       acc50_delta=cluster_bootstrap(((iou>=.5).float()-(base>=.5).float()).numpy(),images_val),
       acc75_delta=cluster_bootstrap(((iou>=.75).float()-(base>=.75).float()).numpy(),images_val),
       box_miou_delta=cluster_bootstrap((iou-base).numpy(),images_val))
out=root/'refine-logs/proposal28';out.mkdir(exist_ok=True)
(out/'cpu_utility_control.json').write_text(json.dumps(report,indent=2))
if chosen:torch.save(dict(weights=w,mean=mu,std=sd,threshold=chosen['threshold'],feature_schema='b4,f4,delta4,log_size_ratio2,advantage2,agreement1',train_calibration_only=True),out/'cpu_utility_model.pt')
print(json.dumps(report,indent=2))
