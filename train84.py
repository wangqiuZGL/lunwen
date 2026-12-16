from pathlib import Path
import json,torch
import torch.nn.functional as F
from edge84 import sample,Edge84
from readout82 import iou,xy
from consensus82 import clip
def load(p):return torch.load(p,map_location='cpu',weights_only=True)
def readval():
    root=Path('../exp82')
    ref=root/'single_group_eval78/S_val'
    rows=json.loads((ref/'manifest.json').read_text())
    d=load(root/'val82/maps.pt')
    d.update(load(ref/'predictions.pt'))
    d['wh']=torch.tensor([[r['original_size'][k] for k in ('width','height')] for r in rows])
    assert len(rows)==10758 and int((iou(d['pred'],d['target'])>=.5).sum())==8092
    return d
def prepare(d,mode,device):
    b,t,wh=[d[k].to(device) for k in ['pred','target','wh']]
    z=d['scores'].to(device)
    feat=torch.cat([sample(b[i:i+512],wh[i:i+512],z[i:i+512],d['scale'],d['bias'],mode) for i in range(0,len(b),512)])
    assert feat.shape==(len(b),4,59) and torch.isfinite(feat).all()
    return feat,b,t,wh
def fit(net,data,seed,epochs=10):
    x,b,t,wh=data
    gen=torch.Generator().manual_seed(seed)
    opt=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.001)
    assert torch.equal(net(x[:64],b[:64]),b[:64])
    losses=[]
    for epoch in range(epochs):
        net.train()
        track=[]
        for idx in torch.randperm(len(x),generator=gen).split(256):
            idx=idx.to(b.device)
            pred=net(x[idx],b[idx])
            truth=t[idx]
            size=b[idx,2:].repeat(1,2).clamp_min(1/24)
            reg=F.smooth_l1_loss((xy(pred)-xy(truth))/size,torch.zeros_like(truth),beta=.05)
            loss=(1-iou(pred,truth)).mean()+reg
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            track.append(loss.detach())
        losses.append(float(torch.stack(track).mean()))
    net.eval()
    return losses
def main():
    torch.set_num_threads(2)
    train=load('cache/train.pt')
    assert len(train['target'])==24125 and (train['target'][:,2:]>0).all()
    val=readval()
    assert val['scale']==train['scale'] and val['bias']==train['bias']
    out=Path('results');out.mkdir(exist_ok=False)
    device='cuda'
    for mode in ['edge','geometry','shuffle','softmax']:
        x=prepare(train,mode,device)
        vx,vb,vt,vwh=prepare(val,mode,device)
        for seed in [84001,84002,84003]:
            torch.manual_seed(seed)
            net=Edge84().to(device)
            losses=fit(net,x,seed)
            with torch.no_grad():
                p=net(vx,vb)
                c=clip(p,vwh.double()).float()
            torch.save(dict(state=net.cpu().state_dict(),losses=losses,pred=p.cpu(),clipped=c.cpu()),out/f'{mode}_{seed}.pt')
            print(mode,seed,losses[0],losses[-1],int((iou(c,vt)>=.5).sum()),flush=True)
if __name__=='__main__':main()
