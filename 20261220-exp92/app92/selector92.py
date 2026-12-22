"""Post-hoc small heads. The model never receives a reference box, alias or image ID as a label input."""
import torch
from torch import nn
import torch.nn.functional as F
from frozen91 import require
from proposal92 import mlp,overlap,match
from decision92 import grouped_loss,outcomes,decision_loss,choose

def snapshot(f,o,t,seed):
    # No ground-truth field is included in the feature vectors.
    base=f['base'][seed]
    feat=torch.cat((o['anchor'][seed],o['features']),1)
    return dict(base=base,boxes=o['boxes'],feat=feat,score=o['score'],
                coarse=f['coarse'],id=t['id'],row=t['row'],query=t['query'],gt=t['gt'])

def training_fields(o,t):
    idx,_=match(o,t)
    a,b=idx[:,:2].unbind(1)
    i=torch.arange(len(a),device=a.device)
    valid=t['paired']&(b>=0)&(overlap(o['boxes'][i,a],t['boxes'][:,0])>=.5)
    valid=valid&(overlap(o['boxes'][i,b.clamp_min(0)],t['boxes'][:,1])>=.5)
    return dict(target=a+1,rival=b+1,valid=valid,paired=t['paired'])

def qualities(d):
    return overlap(d['base'],d['gt']),overlap(d['boxes'],d['gt'][:,None])

class Ranker(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=mlp(128,128,1)
    def forward(self,feat):
        return self.net(feat).squeeze(-1)

class Gate(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=mlp(128*3+13,128,3)
    def forward(self,feat,base,boxes,rank):
        c=feat[:,1:]
        b=feat[:,:1].expand_as(c)
        old=base[:,None,:].expand_as(boxes)
        two=rank.topk(2,dim=1).values
        evidence=torch.stack((rank[:,1:],rank[:,:1].expand_as(rank[:,1:]),
                    two[:,:1].expand_as(rank[:,1:]),(two[:,:1]-two[:,1:]).expand_as(rank[:,1:]),
                    overlap(boxes,old)),2)
        return self.net(torch.cat([c,b,c-b,old,boxes,evidence],2))

def ranking_loss(rank,d,grouped):
    base,cand=qualities(d)
    z=torch.cat([base[:,None],cand],1)
    # IoU is continuous supervision even for rows where every prediction misses.
    score=F.binary_cross_entropy_with_logits(rank,z)
    hits=z>=.5
    logp=rank.log_softmax(1)
    acc=-(logp*hits).sum(1)/hits.sum(1).clamp_min(1)
    score=score+acc.mean()
    if grouped:
        ids=torch.where(d['paired'])[0]
        if len(ids):
            require(len(ids)%4==0,'group split')
            a=rank[ids,d['target'][ids]].reshape(-1,4)
            b=rank[ids,d['rival'][ids]].reshape(-1,4)
            worst,_=grouped_loss(a,b,d['valid'][ids].reshape(-1,4))
            score=score+.25*worst
    return score

def step(model,opt,loss):
    require(bool(torch.isfinite(loss)),'invalid selector loss')
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
    opt.step()

def fit_rank(d,device,grouped,seed):
    torch.manual_seed(seed)
    net=Ranker().to(device)
    opt=torch.optim.AdamW(net.parameters(),lr=.001)
    # Cached rows start with groups of four, followed by ordinary singletons.
    n=len(d['gt'])
    blocks=torch.arange(n//4*4).view(-1,4)
    for _ in range(5):
        order=torch.cat([blocks[torch.randperm(len(blocks))].flatten(),torch.arange(n//4*4,n)])
        for idx in order.split(256):
            x={k:v[idx].to(device) for k,v in d.items()}
            step(net,opt,ranking_loss(net(x['feat']),x,grouped))
    return net.eval().requires_grad_(False)

def targets(d):
    return outcomes(*qualities(d))

def support(d):
    y=targets(d)
    return {name:len(d['id'][(y==c).any(1)].unique()) for name,c in [('repair',2),('harm',0)]}

def fit_gate(d,ranker,device,seed):
    require(min(support(d).values())>=100,'too few distinct repair/harm images')
    torch.manual_seed(seed)
    net=Gate().to(device)
    opt=torch.optim.AdamW(net.parameters(),lr=.001)
    y=targets(d)
    for _ in range(5):
        for ix in torch.randperm(len(y)).split(256):
            x,b,c=[d[k][ix].to(device) for k in ('feat','base','boxes')]
            logits=net(x,b,c,ranker(x))
            step(net,opt,decision_loss(logits,y[ix].to(device)))
    return net.eval().requires_grad_(False)

@torch.no_grad()
def scores(d,ranker,gate,device):
    rank,logs=[],[]
    for ix in torch.arange(len(d['base'])).split(512):
        x,b,c=[d[k][ix].to(device) for k in ('feat','base','boxes')]
        z=ranker(x)
        rank.append(z.cpu())
        logs.append(gate(x,b,c,z).cpu())
    return torch.cat(rank),torch.cat(logs)

def switches(base,boxes,z,logs,t,margin,temp):
    v,k=z[:,1:].max(1)
    simple=torch.where(v-z[:,0]>margin,k+1,0)
    _,decision,_=choose(base,boxes,logs,t,temp)
    return dict(direct=z.argmax(1),margin=simple,gate=decision)

@torch.no_grad()
def calibrate(temp_rows,threshold_rows,ranker,gate,device):
    # Fit temperature and threshold on disjoint RGB groups. Never on validation or test.
    _,l=scores(temp_rows,ranker,gate,device)
    y=targets(temp_rows)
    temp=min([.5,.75,1.,1.5,2.,3.,5.],key=lambda t:float(decision_loss(l/t,y)))
    d=threshold_rows
    z,l=scores(d,ranker,gate,device)
    y=targets(d)-1
    def select(method,options):
        best=(-1.,0.)
        for v in options:
            idx=switches(d['base'],d['boxes'],z,l,min(v,1.),v,temp)[method]
            delta=F.pad(y,(1,0)).gather(1,idx[:,None])
            if float((delta<0).double().mean())<=.0035:
                best=max(best,(float(delta.double().mean()),v))
        require(best[0]>=0,'missing keep baseline')
        return best[1]
    return dict(t=select('gate',[0.,.05,.1,.2,.4,1.]),
                margin=select('margin',[0.,.1,.25,.5,1.,2.,1e9]),temp=temp)

@torch.no_grad()
def predict(encoder,proposer,ranker,gate,params,image,text,wh,seed=84001,mode='gate'):
    f=encoder(image,text,wh,(seed,))
    b=f['base'][seed]
    if mode=='keep':
        return b
    out=proposer(f,(seed,))
    x=torch.cat([out['anchor'][seed],out['features']],1)
    z=ranker(x)
    logs=gate(x,b,out['boxes'],z)
    ids=switches(b,out['boxes'],z,logs,**params)[mode]
    return torch.cat([b[:,None],out['boxes']],1)[torch.arange(len(b),device=b.device),ids]
