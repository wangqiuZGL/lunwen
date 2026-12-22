"""No training, networking or threshold tuning. Read only 96/97 and clean validation archives."""
import os,sys,json,hashlib
from pathlib import Path
os.environ['CUDA_VISIBLE_DEVICES']=''
H=Path(__file__).resolve().parent
D=H.parent/'20261221-exp97'
A=D/'app'
sys.path.insert(0,str(A))
from compare97 import read,scores,torch,np,VAL,mean,clip,xy,overlap
from loss97 import targets
torch.set_num_threads(2)
rgb=read(A/'images96.json')
whs=read(A/'valwh97.json')
cats=read(A/'valcat97.json')
plan=read(A/'protocol96.json')
dirs=[A/'reference',D/'result/R']
orig=read(D/'result/compare_R_vs_reference.json')['results']
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
for f,h in read(A/'code97.json').items():assert sha(A/f)==h
for line in (D/'result/final97-R.sha256').read_text().splitlines():
    h,f=line.split()
    if f.startswith('R/'):assert sha(D/'result'/f)==h
for i in range(1,11):
    assert all(read(x/f'train{i}.json')['schedule']==plan['schedules'][i-1] for x in dirs)
count=lambda x:int(x.sum())
def raw(z,m):
    return float(z[m].double().mean()) if m.any() else None

def grad_probe(x,wh):
    # On strictly interior outputs, image clipping is inactive. Only box-level gradients, not parameter updates.
    c=x['coarse']
    f=x['box']
    g=x['gt']
    size=(448*wh/wh.amax(1,keepdim=True)).round()
    ll=((448-size)//2)/448
    hh=ll+size/448
    valid=((xy(f)[:,:2]>ll+1e-5)&(xy(f)[:,2:]<hh-1e-5)).all(1)&(overlap(c,g)>0)
    _,local,scale,trust,_=targets(c,g)
    t=xy(f).detach().requires_grad_()
    v=torch.cat([(t[:,:2]+t[:,2:])/2,t[:,2:]-t[:,:2]],1)
    primary=.5*(5*(v-g).abs().sum(1)+2*(1-overlap(v,g,giou=True)))
    extra=trust*torch.nn.functional.smooth_l1_loss((t-local)/scale,torch.zeros_like(t),reduction='none',beta=.1).mean(1)
    a,b=[torch.autograd.grad(s.sum(),t)[0] for s in (primary,extra)]
    norms=a.norm(dim=1)*b.norm(dim=1)
    valid&=norms>1e-7
    cosine=(a*b).sum(1)/norms.clamp_min(1e-8)
    return torch.stack([valid,valid&(cosine<0),valid&(cosine>.5)],1).int()
def stages(x,wh):
    c=x['coarse']
    g=x['gt']
    f=x['box']
    z=clip(c,wh).float()
    size=c[:,2:].repeat(1,2)
    nearest=xy(c)+(xy(g)-xy(c)).clamp(-.25*size,.25*size)
    nearest=torch.cat(((nearest[:,:2]+nearest[:,2:])/2,nearest[:,2:]-nearest[:,:2]),1)
    oracle=overlap(clip(nearest,wh).float(),g)
    return overlap(z,g),overlap(f,g),oracle
def crossings(a,b,u,th,mask):
    old=a>=th
    final=b>=th
    can=(u>=th)&~old
    return dict(n=count(mask),coarse=count(old&mask),final=count(final&mask),rescued=count(~old&final&mask),
        broken=count(old&~final&mask),net=count(final&mask)-count(old&mask),can=count(can&mask),
        rescue_in_can=count(can&final&mask),wrong50=count((b<.5)&mask),unreached=count((b<.5)&(u<.5)&mask),
        mean_iou_gain=raw(b-a,mask))
def standardize(a,b,c,d,small,step):
    # Within-split stratified standardization, reference and candidate weighted equally.
    n=int(1/step)
    def get(z,y):
        j=(z.double()*n).floor().long().clamp(0,n-1)+n*small.long()
        w=torch.bincount(j,minlength=2*n).double()/len(j)
        v=torch.bincount(j,weights=(y.ge(.5).double()-z.ge(.5).double()),minlength=2*n).double()/len(j)
        return w,v/w.clamp_min(1e-12)
    w,v=get(a,b)
    u,t=get(c,d)
    ok=(w*u)>0
    return dict(shared_mass=float(((w+u)*ok).sum()*.5),within=float(((t-v)*(u+w)*ok).sum()*50),
                composition=float(((u-w)*(v+t)*ok).sum()*50),rest=float(((u*t-w*v)*~ok).sum()*100))
def stats(e):
    packs=[scores(f,e)[0] for f in dirs]
    registry={}
    tables={}
    keys=[]
    agg=None
    for j,k in enumerate(VAL):
        x,y=[v[k] for v in packs]
        assert all(torch.equal(x[t],y[t]) for t in ('gt','row','id'))
        wh=torch.tensor(whs[k],dtype=torch.double)
        g=x['gt']
        small=g[:,2:].prod(1)*wh.amax(1).square()/wh.prod(1)<.1
        a,b,u=stages(x,wh)
        c,d,v=stages(y,wh)
        all_=small|~small
        masks={'all':all_,'small':small,'larger':~small,'both_below':(a<.5)&(c<.5),
               'both_hit':(a>=.5)&(c>=.5),'only_P_hit':(a>=.5)&(c<.5),'only_R_hit':(a<.5)&(c>=.5),
               'both_reachable_below':(a<.5)&(c<.5)&(u>=.5)&(v>=.5)}
        table={}
        vec={}
        def add(name,t):vec[name]=t.double().numpy()
        for th in [.5,.75]:
            suffix=str(int(th*100))
            hit=[t.ge(th).int() for t in (a,b,c,d)]
            i,l,h,q=hit
            add('coarse'+suffix,h-i)
            add('final'+suffix,q-l)
            add('net'+suffix,q-h-l+i)
            add('rescued'+suffix,(1-h)*q-(1-i)*l)
            add('broken'+suffix,h*(1-q)-i*(1-l))
            for name,m in masks.items():
                if th==.75 and name not in ('all','small','larger'):continue
                table[name+suffix]=[crossings(*z,th,m) for z in [(a,b,u),(c,d,v)]]
                if name!='all':add('net_'+name+suffix,m*(q-h-l+i))
        add('netmiou',d.double()-c-b+a)
        add('coarsemiou',c.double()-a)
        add('finalmiou',d.double()-b)
        add('small_hit50',small*(d.ge(.5).int()-b.ge(.5).int()))
        add('larger_hit50',(~small)*(d.ge(.5).int()-b.ge(.5).int()))
        add('N',all_)
        if j==0:
            keys=list(vec)
            agg=np.zeros((2566,3,len(keys)))
        assert keys==list(vec)
        ix=[registry.setdefault(rgb[str(i)],len(registry)) for i in x['id'].tolist()]
        np.add.at(agg[:,j],ix,np.stack(list(vec.values()),1))
        table['standardize']={str(step):standardize(a,b,c,d,small,step) for step in (.1,.05,.025)}
        table['grad_counts']=[grad_probe(obj,wh).sum(0).tolist() for obj in (x,y)]
        for z,tag in [((a,b,u),'P'),((c,d,v),'R')]:
            table[tag+'_bins']=[crossings(*z,.5,(z[0]>=lo)&(z[0]<hi)) for lo,hi in [(0,.3),(.3,.4),(.4,.5),(.5,.6),(.6,1.1)]]
        tables[k]=table
    assert len(registry)==2566
    def rate(z):return (z[:,:,:-1]/z[:,:,-1:]).mean(1)*100
    meanvec=rate(agg.sum(0,keepdims=True))[0]
    # Convert sampled RGB indices to frequencies, avoiding a 4D temporary array.
    rng=np.random.default_rng(95001)
    draws=[]
    for _ in range(50):
        ii=rng.integers(2566,size=(100,2566))
        freq=np.stack([np.bincount(i,minlength=2566) for i in ii])
        draws.append(rate((freq@agg.reshape(2566,-1)).reshape(100,3,-1)))
    ci=np.percentile(np.concatenate(draws),[2.5,97.5],axis=0).T
    results={name:[float(m),*interval.tolist()] for name,m,interval in zip(keys,meanvec,ci)}
    for k,vv in [('final50','acc50'),('final75','acc75'),('finalmiou','miou')]:
        assert abs(results[k][0]-orig[str(e)]['delta'][vv])<1e-7
        np.testing.assert_allclose(results[k][1:],orig[str(e)]['ci95'][vv],atol=1e-6)
    totals={}
    for name in tables[VAL[0]]:
        if name in ('standardize','grad_counts','P_bins','R_bins'):continue
        totals[name]=[{m:sum(tables[k][name][i][m] for k in VAL) for m in tables[VAL[0]][name][0] if m!='mean_iou_gain'} for i in range(2)]
    totals['grad_counts']=np.sum([tables[k]['grad_counts'] for k in VAL],0).tolist()
    totals['standardize']={step:{key:mean(t['standardize'][step][key] for t in tables.values()) for key in v} for step,v in tables[VAL[0]]['standardize'].items()}
    print(e,{k:[round(y,4) for y in results[k]] for k in ['coarse50','net50','rescued50','broken50','coarse75','net75','netmiou']})
    return dict(delta_and_ci=results,pooled_counts=totals,splits=tables)
res={e:stats(e) for e in [2,6,10]}
(H/'audit98.json').write_text(json.dumps(res,indent=2,allow_nan=False))
print(res[10]['pooled_counts'])
