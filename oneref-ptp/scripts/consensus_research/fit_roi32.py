"""Matched CPU visual-evidence pilot; no GPU, encoder updates or test reads."""
import argparse,json,time
from pathlib import Path
import torch
from torch import nn
import torch.nn.functional as F
from scipy.stats import beta
from fit_utility29 import prepare,evaluate


class Head(nn.Module):
    def __init__(self,kind):
        super().__init__();self.kind=kind
        if kind=='geometry':self.net=nn.Sequential(nn.Linear(17,160),nn.ReLU(),nn.Linear(160,160),nn.ReLU(),nn.Linear(160,1))
        else:
            self.project=nn.Linear(768,16)
            width=305 if kind=='unary' else 561;hidden=64 if kind=='unary' else 32
            self.net=nn.Sequential(nn.Linear(width,hidden),nn.ReLU(),nn.Linear(hidden,1))
    def forward(self,g,regions,text):
        if self.kind=='geometry':return self.net(g).squeeze(-1).tanh()
        v=F.relu(self.project(regions)).permute(0,2,1,3,4,5).flatten(2)
        t=F.relu(self.project(text)).flatten(1)
        if self.kind=='unary':return self.net(torch.cat([v,t[:,None].expand(-1,2,-1),g[:,None].expand(-1,2,-1)],-1)).squeeze(-1)
        return self.net(torch.cat([v.flatten(1),t,g],-1)).squeeze(-1).tanh()


def inputs(folder,mu,sd):
    d=torch.load(folder/'predictions.pt',map_location='cpu',weights_only=True);v=prepare(d)
    c=torch.load(folder/'visual_cache.pt',map_location='cpu',weights_only=True);ids=c['cache_index']
    assert set(torch.where(v['unresolved'])[0].tolist())<=set(ids.tolist())
    return v,ids,((v['x'][ids]-mu)/sd,F.layer_norm(c['regions'].float(),(768,)),F.layer_norm(c['text_cls'].float(),(768,)))


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--ridge',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    a.output.mkdir(exist_ok=False);torch.set_num_threads(4);start=time.monotonic()
    ridge=json.loads(a.ridge.read_text());mu=torch.tensor(ridge['mu']);sd=torch.tensor(ridge['sd'])
    v,ids,inp=inputs(a.root/'roi_train31',mu,sd)
    manifest=json.loads((a.root/'roi_train31/manifest.json').read_text())
    group={g:torch.tensor([m['group']==g for m in manifest]) for g in ['train','calibration','diagnostic']}
    fit=group['train'][ids]&v['unresolved'][ids];cal=group['calibration']&v['unresolved'];diag=group['diagnostic']
    train_inp=tuple(x[fit] for x in inp)
    scores={};models={};trace={}
    z=torch.cat([torch.ones(len(v['x']),1),(v['x']-mu)/sd],1).double()
    scores['ridge']=(z@torch.tensor(ridge['models']['ridge']['weight'],dtype=torch.double)).float()
    for kind in ['geometry','unary','pair']:
        for seed in [42,43,44]:
            torch.manual_seed(seed);m=Head(kind);opt=torch.optim.AdamW(m.parameters(),lr=.001,weight_decay=.001)
            t0=time.monotonic()
            for step in range(100):
                output=m(*train_inp)
                if kind=='unary':loss=F.binary_cross_entropy_with_logits(output,torch.stack([v['base_correct'][ids[fit]],v['flip_correct'][ids[fit]]],1).float())
                else:loss=F.mse_loss(output,v['y'][ids[fit]])
                assert torch.isfinite(loss);opt.zero_grad();loss.backward();norm=nn.utils.clip_grad_norm_(m.parameters(),1.);assert torch.isfinite(norm);opt.step()
            m.eval()
            with torch.no_grad():
                chunks=[]
                for pos in range(0,len(ids),128):
                    result=m(*(x[pos:pos+128] for x in inp));chunks.append(result.sigmoid()[:,1]-result.sigmoid()[:,0] if kind=='unary' else result)
                result=torch.cat(chunks)
            name=f'{kind}_{seed}';score=torch.zeros(len(v['x']));score[ids]=result;scores[name]=score;models[name]=m
            trace[name]=dict(parameters=sum(q.numel() for q in m.parameters()),loss=float(loss),seconds=time.monotonic()-t0)
            (a.output/'progress.json').write_text(json.dumps(trace,indent=2));print('HEAD_COMPLETED',name,json.dumps(trace[name]),flush=True)
        scores[kind+'_ensemble']=torch.stack([scores[f'{kind}_{s}'] for s in [42,43,44]]).mean(0)
    assert len(scores)==13
    policies={};n=int((cal&v['base_correct']).sum());alpha=.05/52
    for name,score in scores.items():
        options=[]
        for t in [0.,.05,.1,.2]:
            chosen=cal&(score>t);k=int((chosen&v['base_correct']&~v['flip_correct']).sum())
            upper=1. if n==0 or k==n else float(beta.ppf(1-alpha,k+1,n-k))
            options.append(dict(threshold=t,switches=int(chosen.sum()),net=int(v['y'][chosen].sum()),risk_upper=upper))
        eligible=[x for x in options if x['risk_upper']<=.1 and x['switches']>=10 and x['net']>0]
        policies[name]=dict(selected=max(eligible,key=lambda x:(x['net'],-x['switches'])) if eligible else None,choices=options)
    (a.output/'locked_policies.json').write_text(json.dumps(dict(policies=policies,thresholds=[0,.05,.1,.2],risk=.1,family_size=52,mu=mu.tolist(),sd=sd.tolist()),indent=2))
    torch.save({name:m.state_dict() for name,m in models.items()},a.output/'heads.pt')
    def assess(v,scores,mask):
        vv={k:t[mask] for k,t in v.items()}
        return {name:evaluate(vv,s[mask],policies[name]['selected']['threshold'] if policies[name]['selected'] else float('inf')) for name,s in scores.items()}
    diagnostic=assess(v,scores,diag)
    vv,vids,vinp=inputs(a.root/'roi_val31',mu,sd);val_scores={}
    vz=torch.cat([torch.ones(len(vv['x']),1),(vv['x']-mu)/sd],1).double()
    val_scores['ridge']=(vz@torch.tensor(ridge['models']['ridge']['weight'],dtype=torch.double)).float()
    for name,m in models.items():
        with torch.no_grad():
            chunks=[]
            for pos in range(0,len(vids),128):
                result=m(*(x[pos:pos+128] for x in vinp));chunks.append(result.sigmoid()[:,1]-result.sigmoid()[:,0] if m.kind=='unary' else result)
            score=torch.zeros(len(vv['x']));score[vids]=torch.cat(chunks);val_scores[name]=score
    for kind in ['geometry','unary','pair']:val_scores[kind+'_ensemble']=torch.stack([val_scores[f'{kind}_{s}'] for s in [42,43,44]]).mean(0)
    report=dict(status='completed',diagnostic=diagnostic,full_val=assess(vv,val_scores,torch.ones(len(vv['x']),dtype=torch.bool)),training=trace,seconds=time.monotonic()-start,
        limits=['Exploratory pilot; no tuning/early stopping on diagnostic or val.', 'Heads differ in input information and likelihood; approximate parameter controls, not exact identical architectures.', 'Backbone frozen; head seeds are not backbone repetitions.', 'Conditional CP bounds require independent calibration images and exchangeability; no unconditional test guarantee.'])
    (a.output/'results.json').write_text(json.dumps(report,indent=2))
    print(json.dumps({part:{name:report[part][name] for name in ['ridge','geometry_ensemble','unary_ensemble','pair_ensemble']} for part in ['diagnostic','full_val']},indent=2))


if __name__=='__main__':main()
