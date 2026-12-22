"""Four sequential box-relative queries. 91 features, calibration and edge model are read-only."""
from cache94 import *
from torch import nn
from consensus82 import clip
from edge84 import Edge84
from collections import defaultdict

def subset(d,ix):
    return {k:v[ix] for k,v in d.items()}

def fetch(k,part=None):
    p=cache/(k+'.pt')
    while not p.exists():
        if (HERE/'cache.exit').exists():raise RuntimeError('cache missing')
        time.sleep(2)
    z=read_weights(p)
    if part is not None:z=subset(z,z['partition']==part)
    return {k:v.cuda() for k,v in z.items()}

class Update(nn.Module):
    def __init__(self,radius):
        super().__init__()
        self.radius=radius
        g=torch.linspace(-.5,.5,5)
        y,x=torch.meshgrid(g,g,indexing='ij')
        self.register_buffer('grid',torch.stack([x,y],-1).reshape(1,25,2))
        self.delta=nn.Linear(128,50)
        nn.init.zeros_(self.delta.weight)
        nn.init.zeros_(self.delta.bias)
        self.key=nn.Linear(64+2+3,128)
        self.loc=nn.Linear(128,25)
        self.step=nn.Sequential(nn.Linear(128*2+25*3+4,192),nn.LayerNorm(192),nn.GELU(),nn.Linear(192,128))
        self.norm=nn.LayerNorm(128)
        self.move=nn.Linear(128,4)
        nn.init.zeros_(self.move.weight)
        nn.init.zeros_(self.move.bias)
    def forward(self,h,box,level):
        sz=box[:,None,2:].clamp_min(1/24)
        offset=self.grid*self.radius+.15*self.delta(h).reshape(-1,25,2).tanh()
        loc=box[:,None,:2]+offset*sz
        u=F.grid_sample(level,2*loc[:,:,None]-1,align_corners=False).squeeze(-1).transpose(1,2)
        key=self.key(torch.cat([u,offset],2))
        a=((key*h[:,None]).sum(2)/128**.5+self.loc(h)+u[:,:,-2]).softmax(1)
        pooled=(key*a[:,:,None]).sum(1)
        h=self.norm(h+self.step(torch.cat([h,pooled,u[:,:,-3:].flatten(1),box],1)))
        d=self.move(h).tanh()
        return h,torch.cat([box[:,:2]+.16*box[:,2:]*d[:,:2],box[:,2:]*torch.exp(.24*d[:,2:])],1)

class Head(nn.Module):
    def __init__(self,guided):
        super().__init__()
        self.guided=guided
        self.feat=nn.Sequential(nn.Linear(288,96),nn.LayerNorm(96),nn.GELU(),nn.Linear(96,64))
        self.query=nn.Sequential(nn.LayerNorm(768),nn.Linear(768,128),nn.LayerNorm(128))
        self.dense=nn.Linear(128,64)
        self.mask=nn.Linear(64,1)
        self.layers=nn.ModuleList([Update(s) for s in (1.7,1.35,1.15,1.)])
    def forward(self,feature,text,coarse,scores,scale,bias):
        x=self.feat(feature.float()/30)
        h=self.query(text)
        logit=self.mask(x).squeeze(2)+(x*self.dense(h)[:,None]).sum(2)/8
        z=scores*scale
        prior=(z+bias).sigmoid() if self.guided else torch.zeros_like(z)
        level=torch.cat([x,logit.sigmoid()[:,:,None],prior[:,:,None],
                         (prior*(z-z.mean(1,keepdim=True)))[:,:,None]],2).transpose(1,2).reshape(-1,67,24,24)
        box=coarse
        boxes=[]
        for layer in self.layers:
            h,box=layer(h,box,level)
            boxes.append(box)
        return boxes,logit

def forward(net,b,par):
    return net(b['features'],b['text'],b['coarse'],b['scores'],par['scale'],par['bias'])

def loss(boxes,logits,b):
    gt=b['gt']
    def dist(z):
        return 5*(z-gt).abs().sum(1)+2*(1-overlap(z,gt,giou=True))
    fit=sum(w*dist(box) for w,box in zip((.1,.2,.3,.4),boxes)).mean()
    m=b['mask']
    valid=b['valid']
    p=logits.sigmoid()
    ce=F.binary_cross_entropy_with_logits(logits,(m/valid.clamp_min(1e-7)).clamp(0,1),reduction='none')
    seg=(ce*valid).sum(1)/valid.sum(1).clamp_min(1)+1-(2*(m*p).sum(1)+1)/((valid*p+m).sum(1)+1)
    return fit+.3*seg.mean()

def edgehead():
    e=Edge84()
    e.load_state_dict(read_weights(cfg.base/'heads.pt')['states']['edge84001']['state'])
    return e.eval().cuda().requires_grad_(False)

def parameters():
    return {k:v.cuda() for k,v in read_weights(cache/'params.pt').items() if k!='proj'}

def train(arm,trainset,par,epochs=2,seed=94001):
    torch.manual_seed(seed)
    net=Head(arm=='C').cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=.0003,weight_decay=.01)
    batches=(len(trainset['gt'])+63)//64
    sched=torch.optim.lr_scheduler.OneCycleLR(opt,max_lr=.0003,total_steps=batches*epochs,pct_start=.1)
    tic=time.time()
    history=[]
    for ep in range(epochs):
        sums=[]
        for j,ix in enumerate(torch.randperm(len(trainset['gt']),device='cuda').split(64)):
            b=subset(trainset,ix)
            boxes,logits=forward(net,b,par)
            if j==0 and ep==0:
                assert torch.equal(boxes[-1],b['coarse'])
            v=loss(boxes,logits,b)
            opt.zero_grad(set_to_none=True)
            v.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            sched.step()
            sums.append(v.detach())
        history.append(float(torch.stack(sums).mean()))
        print(arm,ep+1,history,round(time.time()-tic,1),flush=True)
    save(HERE/(arm+str(seed)+'.pt'),dict(weights=net.state_dict(),loss=history,epochs=epochs,seed=seed,arm=arm))
    return net.eval()

@torch.no_grad()
def predictions(models,d,par,edge):
    chunks=defaultdict(list)
    for ix in torch.arange(len(d['gt']),device='cuda').split(128):
        b=subset(d,ix)
        def post(box):
            return edge.refine(box,b['wh'],b['scores'],par['scale'],par['bias'])
        chunks['A'].append(b['edge'])
        chunks['A_recomputed'].append(post(b['coarse']))
        chunks['raw'].append(b['coarse'])
        for arm,model in models.items():
            boxes,_=forward(model,b,par)
            chunks[arm+'_coarse'].append(boxes[-1])
            chunks[arm].append(post(boxes[-1]))
    return {k:torch.cat(t) for k,t in chunks.items()}

def metrics(d,pred):
    q=overlap(pred,d['gt'])
    return [float(100*(q>=z).double().mean()) for z in (.5,.75)]+[float(100*q.double().mean())]

def evaluate(models,par,part):
    edge=edgehead()
    rows={}
    for k in VAL:
        d=fetch(k,part)
        p=predictions(models,d,par,edge)
        print(k,len(d['gt']),flush=True)
        rows[k]={t:metrics(d,b) for t,b in p.items()}
        save(HERE/f'screen_{part}_{k}.pt',dict({t:b.cpu() for t,b in p.items()},**{t:d[t].cpu() for t in ('row','id','gt')}))
        del d
    macro={t:[round(sum(v[t][j] for v in rows.values())/3,5) for j in range(3)] for t in next(iter(rows.values()))}
    print('macro',macro,flush=True)
    (HERE/f'screen_{part}.json').write_text(json.dumps(dict(per_split=rows,macro=macro),indent=2))

if __name__=='__main__':
    torch.set_num_threads(3)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    par=parameters()
    if sys.argv[1]=='fit':
        d=fetch('pilot')
        models={arm:train(arm,d,par) for arm in ('B','C')}
        del d
        evaluate(models,par,0)
    else:
        raise ValueError('fit only')
