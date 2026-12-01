"""CPU matched controls. Fit/calibrate only new official-train image groups."""
import argparse,json
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import beta
from run_spatial_readout_probe import iou_giou,corners


def clip(box,bounds):
    c=corners(box);c=torch.maximum(torch.minimum(c,bounds[:,[2,3,2,3]]),bounds[:,[0,1,0,1]])
    return torch.cat(((c[:,:2]+c[:,2:])/2,c[:,2:]-c[:,:2]),-1)


def prepare(d):
    b,f=d['pred']['original'],d['pred']['flip'];a=d['score_advantage']
    x=torch.cat([b,f,f-b,(f[:,2:].clamp_min(1e-5)/b[:,2:].clamp_min(1e-5)).log(),a,d['agreement'][:,None]],1).float()
    unresolved=(d['agreement']<.5)&~d['skip']&~((a>.02).all(-1)|(a<-.02).all(-1))
    bounds=d['image_bounds'];bp,fp=clip(b,bounds),clip(f,bounds)
    bi=iou_giou(bp,d['target'],evaluation=True)[0];fi=iou_giou(fp,d['target'],evaluation=True)[0]
    key='both_maps_clipped' if 'both_maps_clipped' in d['pred'] else 'verified_consensus_0.02'
    return dict(x=x,unresolved=unresolved,base_correct=bi>=.5,flip_correct=fi>=.5,
                y=(fi>=.5).float()-(bi>=.5).float(),base=d['pred'][key],flip=fp,gt=d['target'])


def evaluate(v,scores,threshold):
    chosen=v['unresolved']&(scores>threshold)
    pred=torch.where(chosen[:,None],v['flip'],v['base'])
    iou=iou_giou(pred,v['gt'],evaluation=True)[0];old=iou_giou(v['base'],v['gt'],evaluation=True)[0]
    return dict(samples=len(iou),switches=int(chosen.sum()),acc50=float((iou>=.5).float().mean()*100),
        acc75=float((iou>=.75).float().mean()*100),box_miou=float(iou.mean()*100),
        delta_acc50_pp=float(((iou>=.5).float()-(old>=.5).float()).mean()*100),
        corrected=int(((iou>=.5)&(old<.5)).sum()),regressed=int(((iou<.5)&(old>=.5)).sum()))


def main():
    p=argparse.ArgumentParser();p.add_argument('--folder',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();torch.set_num_threads(4)
    d=torch.load(a.folder/'predictions.pt',map_location='cpu',weights_only=True)
    manifest=json.loads((a.folder/'manifest.json').read_text());assert len({m['image'] for m in manifest})==len(manifest)
    v=prepare(d);groups={g:torch.tensor([m['group']==g for m in manifest]) for g in ['train','calibration','diagnostic']}
    fit=groups['train']&v['unresolved'];cal=groups['calibration']&v['unresolved'];diag=groups['diagnostic']
    counts={g:dict(images=int(mask.sum()),conflicts=int((mask&v['unresolved']).sum()),
        rescue=int((mask&v['unresolved']&(v['y']>0)).sum()),harm=int((mask&v['unresolved']&(v['y']<0)).sum())) for g,mask in groups.items()}
    a.output.mkdir(parents=True,exist_ok=True)
    if min(counts['train']['rescue'],counts['train']['harm'])<64 or min(counts['calibration']['rescue'],counts['calibration']['harm'])<32:
        (a.output/'results.json').write_text(json.dumps(dict(status='insufficient_eligible_events',counts=counts),indent=2));print(json.dumps(counts));return
    mu=v['x'][fit].mean(0);sd=v['x'][fit].std(0).clamp_min(1e-5);x=(v['x']-mu)/sd
    z=torch.cat([torch.ones(len(x),1),x],1).double();penalty=torch.eye(18,dtype=torch.double)*10;penalty[0,0]=0
    solve=lambda target:torch.linalg.solve(z[fit].T@z[fit]+penalty,z[fit].T@target[fit].double())
    ridge=solve(v['y']);unary_diff=solve(v['flip_correct'].float())-solve(v['base_correct'].float())
    assert torch.allclose(ridge,unary_diff,atol=1e-8), 'Linear utility/unary difference equivalence failed'
    models={'ridge':dict(kind='ridge',weight=ridge.tolist())};scores={'ridge':(z@ridge).float()}
    for kind in ['unary_logistic','three_class']:
        for seed in [42,43,44]:
            torch.manual_seed(seed);model=torch.nn.Linear(17,2 if kind=='unary_logistic' else 3)
            optimizer=torch.optim.Adam(model.parameters(),lr=.01)
            for step in range(500):
                logits=model(x[fit])
                if kind=='unary_logistic':loss=F.binary_cross_entropy_with_logits(logits,torch.stack([v['base_correct'][fit],v['flip_correct'][fit]],1).float())
                else:loss=F.cross_entropy(logits,(v['y'][fit]+1).long())
                loss=loss+(10/int(fit.sum()))*model.weight.square().sum();optimizer.zero_grad();loss.backward();optimizer.step()
            with torch.no_grad():
                logits=model(x);prob=logits.sigmoid() if kind=='unary_logistic' else logits.softmax(-1)
                score=prob[:,1]-prob[:,0] if kind=='unary_logistic' else prob[:,2]-prob[:,0]
            name=f'{kind}_{seed}';scores[name]=score
            models[name]=dict(kind=kind,weight=model.weight.detach().tolist(),bias=model.bias.detach().tolist())
        scores[kind+'_ensemble']=torch.stack([scores[f'{kind}_{s}'] for s in [42,43,44]]).mean(0)
    assert len(scores)==9
    locked={};policies=36;rho=.10;alpha=.05/policies;n=int((cal&v['base_correct']).sum())
    for name,score in scores.items():
        choices=[]
        for threshold in [0.,.05,.1,.2]:
            switch=cal&(score>threshold);harm=int((switch&v['base_correct']&~v['flip_correct']).sum())
            upper=1. if n==0 or harm==n else float(beta.ppf(1-alpha,harm+1,n-harm))
            choices.append(dict(threshold=threshold,switches=int(switch.sum()),harm=harm,
                                net=int(v['y'][switch].sum()),risk_upper=upper))
        eligible=[c for c in choices if c['risk_upper']<=rho and c['switches']>=10 and c['net']>0]
        selected=max(eligible,key=lambda c:(c['net'],-c['switches'])) if eligible else None
        locked[name]=dict(selected=selected,calibration_choices=choices)
    # Write fitted weights and policies before evaluating untouched diagnostic rows.
    (a.output/'locked_policies.json').write_text(json.dumps(dict(mu=mu.tolist(),sd=sd.tolist(),models=models,
        policies=locked,risk_budget=rho,family_policies=policies,confidence=.95,risk_denominator=n),indent=2))
    results={}
    diagnostic={k:value[diag] for k,value in v.items()}
    for name,score in scores.items():
        threshold=locked[name]['selected']['threshold'] if locked[name]['selected'] else float('inf')
        results[name]=evaluate(diagnostic,score[diag],threshold)
    report=dict(status='completed',counts=counts,diagnostic=results,
        linear_unary_equivalence_verified=True,regularization='Fixed per-coefficient L2=10/n_fit for logistic heads, lambda10 ridge; differing likelihood losses',diagnostic_event_count_sufficient=min(counts['diagnostic']['rescue'],counts['diagnostic']['harm'])>=64,
        risk_event='switch & B_wrong | A_correct & fixed_rule_unresolved',
        scope='Official-train image-disjoint diagnostic; conditional CP bounds assume independent eligible calibration images and exchangeability; not an unconditional test guarantee')
    (a.output/'results.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))


if __name__=='__main__':main()
