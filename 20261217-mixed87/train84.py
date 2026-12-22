from pathlib import Path
import json,torch
import torch.nn.functional as F
from edge84 import sample,Edge84
from readout82 import iou,xy
from consensus82 import clip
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
