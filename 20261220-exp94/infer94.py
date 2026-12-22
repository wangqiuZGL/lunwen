"""One RGB image, one expression, no annotations. Select using predicted spatial entropy."""
from views94 import Flexible
import argparse,json,math
import torch
import numpy as np
from PIL import Image
import torch.nn.functional as F
from geometry93 import overlap

def image_view(im,longest,canvas):
    w0,h0=im.size
    unit=max(w0,h0)
    nw,nh=[round(x*longest/unit) for x in im.size]
    l,t=(canvas-nw)//2,(canvas-nh)//2
    a=torch.from_numpy(np.asarray(im.resize((nw,nh),Image.Resampling.BILINEAR)).copy()).float()/255.
    a=(a-torch.tensor([.485,.456,.406]))/torch.tensor([.229,.224,.225])
    x=F.pad(a.permute(2,0,1),(l,canvas-l-nw,t,canvas-t-nh))
    ol,ot=[(384-round(v*384/unit))//2 for v in im.size]
    ratio=longest/canvas
    offset=torch.tensor([l,t])/canvas-torch.tensor([ol,ot])*ratio/384
    return x,torch.tensor([ratio,ratio]),offset

def choose(boxes,scores,scale,bias=None,rule='confidence'):
    p=(scores*scale).softmax(-1)
    c=1+(p*p.clamp_min(1e-10).log()).sum(-1)/math.log(576)
    if rule=='strong':
        lo=boxes[:,:,:2]-boxes[:,:,2:]/2
        hi=boxes[:,:,:2]+boxes[:,:,2:]/2
        grid=torch.arange(24,device=p.device,dtype=torch.float)
        frac=(torch.minimum(grid+1,hi[...,None]*24)-torch.maximum(grid,lo[...,None]*24)).clamp(0,1)
        area=(frac[:,:,0,None,:]*frac[:,:,1,:,None]).flatten(2)
        region=(scores*scale+bias).sigmoid()
        quality=(p*area).sum(2)+2*(region*area).sum(2)/(region.sum(2)+area.sum(2).clamp_min(1e-6))+.5*c
        idx=quality.argmax(1)
        return boxes[torch.arange(len(boxes),device=p.device),idx],idx,c
    assert rule=='confidence'
    idx=c.argmax(-1)
    cand=boxes[torch.arange(len(boxes),device=boxes.device),idx]
    keep=overlap(cand,boxes[:,0])>=.5
    return torch.where(keep[:,None],boxes[:,0],cand),idx.masked_fill(keep,0),c

@torch.no_grad()
def infer(net,im,text,rule='confidence'):
    im=im.convert('RGB')
    wh=torch.tensor([im.size],device='cuda')
    x,_,_=image_view(im,384,384)
    f=net(x[None].cuda(),[text],wh)
    boxes=[f['base'][84001]]
    scores=[f['scores']]
    for longest,canvas in ((368,384),(448,448)):
        x,r,offset=image_view(im,longest,canvas)
        b,_,sc=net.view(x[None].cuda(),[text],wh,r[None].cuda(),offset[None].cuda())
        boxes.append(b)
        scores.append(sc)
    out,idx,conf=choose(torch.stack(boxes,1),torch.stack(scores,1),net.scale,net.bias,rule)
    p=out[0].cpu()
    l,t=[(384-round(v*384/max(im.size)))//2 for v in im.size]
    xy=torch.cat([p[:2]-.5*p[2:],p[:2]+.5*p[2:]])*384
    xy=(xy-torch.tensor([l,t,l,t]))*max(im.size)/384
    return dict(xyxy_pixels=torch.minimum(xy.clamp_min(0),torch.tensor(im.size*2)).tolist(),
                longest_side=[384,368,448][int(idx.item())],concentration=conf[0].tolist())

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('base','spm','image','text'):p.add_argument('--'+k,required=True)
    p.add_argument('--rule',choices=['confidence','strong'],default='confidence')
    a=p.parse_args()
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    model=Flexible(a.base,a.spm,device='cuda')
    with Image.open(a.image) as im:
        print(json.dumps(infer(model,im,a.text,a.rule),allow_nan=False))
