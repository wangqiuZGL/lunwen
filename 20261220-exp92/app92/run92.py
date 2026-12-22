"""No autorun. Separate CUDA probe, candidate training and selector stages. No network code."""
import argparse, json, math, os, time, hashlib
from pathlib import Path
import torch
from data92 import Plan,Samples,VAL
from frozen91 import Frozen91,require,sha,read_weights,SEEDS
from proposal92 import Proposals,loss
import selector92 as sel
from measure92 import oracle,macro,summarize,paired_interval

HERE=Path(__file__).resolve().parent
L=HERE.parents[1]
def digest(x):
    return hashlib.sha256(json.dumps(x,sort_keys=True).encode()).hexdigest()

def save(path,data):
    tmp=path.with_suffix(path.suffix+'.tmp')
    if path.suffix=='.pt':
        torch.save(data,tmp)
    else:
        tmp.write_text(json.dumps(data,indent=2,allow_nan=False),encoding='utf-8')
    os.replace(tmp,path)

def config():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=('check','probe','propose','select','release'),nargs='?',default='check')
    p.add_argument('--assets',type=Path,default=L/'20261218-full90/app')
    p.add_argument('--indices',type=Path,default=HERE.parent)
    p.add_argument('--old',type=Path,default=L/'20261218-full91/completed')
    p.add_argument('--spm',type=Path,default=L/'20261208-replication74/runtime/assets/beit3.spm')
    p.add_argument('--images',type=Path)
    p.add_argument('--out',type=Path)
    p.add_argument('--scope',choices=['pilot','full'],default='pilot')
    p.add_argument('--mask',choices=['object','rectangle'],default='object')
    p.add_argument('--micro',type=int,choices=(4,8,16,32),default=8)
    p.add_argument('--workers',type=int,default=2)
    p.add_argument('--seed',type=int,default=92001)
    p.add_argument('--execute',action='store_true')
    p.add_argument('--lock',help='SHA256 of the validation selection lock for release')
    return p.parse_args()

def batches(a,plan,part,ep=0):
    ds=Samples(plan,a.images,part,ep,a.mask=='rectangle')
    return torch.utils.data.DataLoader(ds,batch_size=a.micro,shuffle=False,num_workers=a.workers,
                 generator=torch.Generator().manual_seed(92001+ep),pin_memory=True)

def transfer(t,device):
    return {k:v.to(device,non_blocking=True) if isinstance(v,torch.Tensor) and k!='count' else v
            for k,v in t.items()}

def forward(a,encoder,model,t):
    f=encoder(t['image'],t['text'],t['wh'],a.seeds)
    return f,model(f,a.seeds)

def combined(chunks):
    return {k:torch.cat([x[k] for x in chunks],0) for k in chunks[0]}

@torch.no_grad()
def collect(a,plan,encoder,model,part,epoch,only_first=False):
    model.eval()
    buf={s:[] for s in a.seeds[:1] if only_first}
    if not only_first:
        buf={s:[] for s in a.seeds}
    loader=batches(a,plan,part,epoch)
    for b in loader:
        t=transfer(b,a.device)
        f,o=forward(a,encoder,model,t)
        group=sel.training_fields(o,t) if part=='paired' else {}
        for s in buf:
            d=dict(sel.snapshot(f,o,t,s),**group)
            buf[s].append({k:v.detach().cpu() for k,v in d.items()})
    result={s:combined(chunks) for s,chunks in buf.items()}
    ref=result[a.seeds[0]]
    require(list(zip(ref['row'].tolist(),ref['query'].tolist()))==
            [(j,q) for j,q,_ in loader.dataset.spec],'sample order drift')
    if part in VAL:
        require(ref['row'].tolist()==list(range(len(plan.val[part]))),'incomplete validation')
    return result

def verify_baseline(a,k,s,d):
    # Only the three clean validation splits may be accessed before model lock.
    require(k in VAL,'forbidden split')
    ref=json.loads((a.old/'val.json').read_bytes())[k]['edge'+str(s)]
    z=sel.qualities(d)[0]
    require(len(z)==ref['n'] and abs(float((z>=.5).double().mean()*100)-ref['acc50'])<.025
            and abs(float(z.double().mean()*100)-ref['miou'])<.002,'91 validation drift '+k)

def criteria(m):
    return m['available']>=6 and m['wrong']>=55 and m['border']>=50 and m['far']>=35

def fit_epoch(a,plan,encoder,model,opt,ep):
    model.train()
    loader=batches(a,plan,'paired',ep)
    n=len(loader.dataset)
    steps=math.ceil(n/32)
    total=steps*a.limit
    seen=0
    opt.zero_grad(set_to_none=True)
    for i,b in enumerate(loader):
        t=transfer(b,a.device)
        count=len(t['image'])
        start=(seen//32)*32
        if seen==start:
            j=ep*steps+start//32
            warm=math.ceil(total*.05)
            mult=(j+1)/warm if j<warm else .5*(1+math.cos(math.pi*(j-warm)/(total-warm)))
            for group in opt.param_groups:
                group['lr']=.0002*mult
        _,o=forward(a,encoder,model,t)
        parts=loss(o,t)
        value=sum(parts.values())
        require(bool(torch.isfinite(value)),'invalid proposal loss')
        (value*count/min(32,n-start)).backward()
        seen+=count
        if seen%32==0 or seen==n:
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            opt.zero_grad(set_to_none=True)
        if i%100==0:
            print('proposal',ep+1,seen,n,{k:round(float(v.detach()),4) for k,v in parts.items()},flush=True)
    require(seen==n,'incomplete epoch')

def propose(a,plan,encoder,model):
    latest=a.out/'last.pt'
    opt=torch.optim.AdamW(model.parameters(),lr=.0002,weight_decay=.01)
    history=[]
    if latest.exists():
        state=read_weights(latest)
        require(state['run']==a.run,'resume identity mismatch')
        history=state['history']
        model.load_state_dict(state['model'])
        opt.load_state_dict(state['optimizer'])
    start=len(history)
    require(start<a.limit,'proposal budget exhausted')
    if start:
        require(start%2==1 or a.scope=='full','pilot completed')
        if start>=2:
            prev=history[(start//2)*2-1]
            report=json.loads((a.out/('result%d.json'%prev['epoch'])).read_bytes())
            require(report['run']==a.run and report['continue'],'previous gate failed')
    stop=min(a.limit,2*(start//2+1))
    for ep in range(start,stop):
        torch.manual_seed(a.seed+ep)
        tic=time.monotonic()
        fit_epoch(a,plan,encoder,model,opt,ep)
        tab={}
        for k in VAL:
            d=collect(a,plan,encoder,model,k,ep,True)[a.seeds[0]]
            verify_baseline(a,k,a.seeds[0],d)
            tab[k]=oracle(d)
        m=macro(tab)
        record=dict(epoch=ep+1,per_split=tab,macro=m,coverage_ok=criteria(m),seconds=time.monotonic()-tic)
        history.append(record)
        save(latest,dict(run=a.run,model=model.state_dict(),optimizer=opt.state_dict(),history=history))
        save(a.out/'history.json',history)
        print(json.dumps(record),flush=True)
    print('STOP. Inspect coverage before the separate selector stage.')

def evaluate_heads(a,plan,encoder,model,state,epoch):
    # All assessors are trained on predictions from exactly this frozen snapshot.
    model.eval().requires_grad_(False)
    val={k:collect(a,plan,encoder,model,k,epoch) for k in VAL}
    train={k:collect(a,plan,encoder,model,k,epoch) for k in ('paired','natural','temp','threshold')}
    results={}
    weights={}
    for s in a.seeds:
        paired,natural,temperature,threshold=(train[k][s] for k in ('paired','natural','temp','threshold'))
        q=paired['valid'][paired['paired']].view(-1,4)
        nvalid=int(q.all(1).sum())
        print('valid pairs',nvalid,len(q),'support',sel.support(natural),flush=True)
        require(nvalid>0,'no usable groups')
        methods={}
        for grouped in (False,True):
            name='group' if grouped else 'ordinary'
            rank=sel.fit_rank(paired,a.device,grouped,a.seed+s)
            gate=sel.fit_gate(natural,rank,a.device,a.seed+s)
            params=sel.calibrate(temperature,threshold,rank,gate,a.device)
            weights[(s,name)]=dict(rank=rank.state_dict(),gate=gate.state_dict(),params=params)
            per={m:{} for m in ('direct','margin','gate')}
            changes={m:[] for m in per}
            for k in VAL:
                d=val[k][s]
                verify_baseline(a,k,s,d)
                z,g=sel.scores(d,rank,gate,a.device)
                for m,idx in sel.switches(d['base'],d['boxes'],z,g,**params).items():
                    per[m][k],delta=summarize(d,idx)
                    changes[m].append((d['id'],delta))
            for m in per:
                methods[name+'_'+m]=dict(per_split=per[m],macro=macro(per[m]),ci=paired_interval(changes[m]))
        results[s]=dict(arms=methods,valid_groups=nvalid,groups=len(q),support=sel.support(natural))
    arm='group_gate'
    avg=macro({s:v['arms'][arm]['macro'] for s,v in results.items()})
    keep=all(min(row['gain'] for row in v['arms'][arm]['per_split'].values())>=-.2
             and v['arms'][arm]['ci'][0]>0 for v in results.values())
    ok=keep and avg['gain']>=.50 and avg['harm']<=.35 and avg['acc75']>=avg['base75']-.20
    if a.scope=='full':
        ok=ok and all(v['arms'][arm]['per_split'][k]['gain']>0 for v in results.values() for k in VAL[1:])
        if epoch==2:
            ok=ok and avg['gain']>=1.
        elif epoch==4:
            last=json.loads((a.out/'result2.json').read_bytes())['macro']['final']
            ok=ok and (avg['final']>=89 or (avg['final']>=88.5 and avg['final']-last>=.4))
    path=a.out/('frozen%d.pt'%epoch)
    save(path,dict(run=a.run,epoch=epoch,model=state['model'],heads=weights))
    meta={'run':a.run,'epoch':epoch,'sha':sha(path),'results':results,'macro':avg,'continue':ok}
    save(a.out/('result%d.json'%epoch),meta)
    print('full arm',avg,'gate passed',ok,flush=True)
    if a.scope=='full':
        lock=a.out/'selected.json'
        if not lock.exists() or avg['final']>json.loads(lock.read_bytes())['final']:
            save(lock,dict(run=a.run,epoch=epoch,sha=meta['sha'],final=avg['final'],arm=arm))
        print('selection digest',sha(lock))

def select(a,plan,encoder,model):
    state=read_weights(a.out/'last.pt')
    require(state['run']==a.run,'selection identity')
    rec=state['history'][-1]
    require(rec['epoch']%2==0 and rec['coverage_ok'],'coverage gate failed or unfinished stage')
    require(not (a.out/('result%d.json'%rec['epoch'])).exists(),'selection already completed')
    model.load_state_dict(state['model'])
    evaluate_heads(a,plan,encoder,model,state,rec['epoch'])


@torch.no_grad()
def release(a,plan,encoder,model):
    # Only unlock all original split rows after the exact selected snapshot has been fixed.
    from data92 import checked
    lock=a.out/'selected.json'
    require(a.scope=='full' and a.lock and sha(lock)==a.lock,'locked full run required')
    rec=json.loads(lock.read_bytes())
    path=a.out/('frozen%d.pt'%rec['epoch'])
    require(rec['run']==a.run and rec['arm']=='group_gate' and sha(path)==rec['sha'],'release identity')
    require(not (a.out/'official.json').exists(),'already released')
    state=read_weights(path)
    require(state['run']==a.run and state['epoch']==rec['epoch'],'wrong model')
    model.load_state_dict(state['model'])
    model.eval()
    models={}
    for s in a.seeds:
        v=state['heads'][(s,'group')]
        rank=sel.Ranker().to(a.device)
        gate=sel.Gate().to(a.device)
        rank.load_state_dict(v['rank'])
        gate.load_state_dict(v['gate'])
        models[s]=(rank.eval(),gate.eval(),v['params'])
    db=checked(a.assets/'inputs/instances_nogoogle.json')
    keys=VAL+('testA_refcoco_unc','testB_refcoco_unc','testA_refcocoplus_unc','testB_refcocoplus_unc','test_refcocog_umd')
    table={}
    # Dataset alias is confined to this function; the development plan stays untouched.
    import copy
    official=copy.copy(plan)
    official.val={}
    for k in keys:
        official.val[VAL[0]]=db[k]
        cache=collect(a,official,encoder,model,VAL[0],0)
        per={}
        for s,(rank,gate,params) in models.items():
            d=cache[s]
            z,g=sel.scores(d,rank,gate,a.device)
            idx=sel.switches(d['base'],d['boxes'],z,g,**params)['gate']
            per[s]=summarize(d,idx)[0]
            save(a.out/('pred_'+k+'_'+str(s)+'.pt'),dict(row=d['row'],id=d['id'],idx=idx,
                 pred=torch.cat((d['base'][:,None],d['boxes']),1)[torch.arange(len(idx)),idx],gt=d['gt']))
        table[k]=dict(per_seed=per,mean=macro(per))
    save(a.out/'official.json',dict(lock=a.lock,rows=table,mean=macro({k:v['mean'] for k,v in table.items()})))

@torch.no_grad()
def parity(a,plan,encoder):
    check=HERE/'parity91.json'
    require(sha(check)=='aa546c9bc6b96aac5926c1ed417b5f9a6b5e3c4dfce8b52788f0821051baa609','validation probe checksum')
    cache=json.loads(check.read_bytes())
    error={}
    for k in VAL:
        subset=torch.utils.data.Subset(Samples(plan,a.images,k),range(32))
        b=transfer(next(iter(torch.utils.data.DataLoader(subset,batch_size=32))),a.device)
        z=encoder(b['image'],b['text'],b['wh'],SEEDS)
        pred=cache[k]
        require(torch.allclose(b['gt'].cpu(),torch.tensor(pred['gt']),atol=1e-6),'target coordinate mismatch')
        pairs=[(z['coarse'],pred['box'])]+[(z['base'][s],pred['edge'][str(s)]) for s in SEEDS]
        error[k]=max(float((v.cpu()-torch.tensor(ref)).abs().max()) for v,ref in pairs)
        print('91 protected branch',k,error[k],flush=True)
        require(error[k]<.001,'old predictions changed')
    return error

def main():
    a=config()
    torch.set_num_threads(3)
    if a.action!='check':
        require(a.execute and a.images and a.out,'explicit execution, image path and output required')
        require(a.images.is_dir() and torch.cuda.is_available(),'GPU or images unavailable')
    a.seeds=SEEDS if a.scope=='full' else SEEDS[:1]
    a.limit=6 if a.scope=='full' else 2
    a.device='cpu' if a.action=='check' else 'cuda'
    torch.manual_seed(a.seed)
    plan=Plan(a.assets,a.indices,a.scope=='full')
    encoder=Frozen91(a.old,a.spm,a.device)
    model=Proposals().to(a.device)
    identity=dict(code={p.name:sha(p) for p in HERE.glob('*.py')},scope=a.scope,mask=a.mask,
                  seed=a.seed,micro=a.micro,steps=math.ceil(len(plan.fit)/32))
    a.run=digest(identity)
    if a.action=='check':
        print('CPU only. Loaded pinned weights and audited split plan.',a.run,identity['steps'])
        return
    require(a.out.resolve()!=a.old.resolve() and a.old.resolve() not in a.out.resolve().parents,'old output protected')
    a.out.mkdir(parents=True,exist_ok=True)
    # Linux GPU worker, one writer. No uploader, auto-resume service or background job.
    import fcntl
    lock=(a.out/'runner.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    stamp=a.out/'identity.json'
    if stamp.exists():
        require(digest(json.loads(stamp.read_bytes()))==a.run,'different code or protocol')
    else:
        require(a.action=='probe' and not any(p.name!='runner.lock' for p in a.out.iterdir()),'use a fresh directory and probe')
        save(stamp,identity)
    if a.action=='probe':
        require(not (a.out/'last.pt').exists(),'probe before training')
        model.eval()
        torch.cuda.reset_peak_memory_stats()
        reference=parity(a,plan,encoder)
        with torch.no_grad():
            n=0
            for b in batches(a,plan,'paired'):
                t=transfer(b,a.device)
                f,o=forward(a,encoder,model,t)
                require(bool(torch.isfinite(sum(loss(o,t).values()))),'probe loss')
                for s in a.seeds:
                    require(torch.equal(sel.choose(f['base'][s],o['boxes'],o['boxes'][...,:3],1.)[0],
                                        f['base'][s]),'keep failed')
                n+=len(b['image'])
                if n>=32: break
            require(n==32,'probe incomplete')
            report=dict(run=a.run,n=n,forward_peak=torch.cuda.max_memory_allocated(),parity=reference)
            print(report)
            save(a.out/'probe.json',report)
        return
    require(json.loads((a.out/'probe.json').read_bytes())['run']==a.run,'probe required')
    require(a.action=='release' or not (a.out/'official.json').exists(),'released experiment is locked')
    {'propose':propose,'select':select,'release':release}[a.action](a,plan,encoder,model)

if __name__=='__main__':
    main()

