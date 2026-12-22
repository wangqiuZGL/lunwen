"""Explicit stages. Local files only. No remote backup, shell calls or automatic next run."""
import hashlib
import math
import json
import time
import random
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from torch.utils.checkpoint import checkpoint
from data93 import Corpus, Samples, PIN, VAL
from frozen91 import MODEL, HEADS, SPM, sha, require, read_weights
from model93 import Net
from loss93 import base_loss, exchanges, extra, gradients
from evaluate93 import reference, summary, interval

ROOT=Path(__file__).resolve().parent


def save(path,value):
    temp=path.with_suffix(path.suffix+'.tmp')
    if path.suffix=='.json':
        temp.write_text(json.dumps(value,indent=2,allow_nan=False),encoding='utf8')
    else:
        torch.save(value,temp)
    temp.replace(path)


def protocol(a):
    versions={p.name:sha(p) for p in sorted(ROOT.glob('*.py'))}
    return dict(experiment=93,code=versions,assets=PIN,model=MODEL,edge=HEADS,spm=SPM,
                precision=a.precision,micro=a.micro)


def setup(a):
    require(torch.cuda.is_available(),'CUDA required for paid stages')
    if a.precision=='bf16':
        require(torch.cuda.is_bf16_supported(),'BF16 unavailable')
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    c=Corpus(a)
    # Check the required image set before paying for any forward or update.
    if a.mode=='scan':
        ids={c.train[j]['image_id'] for j,q,g in c.schedule('pilot',scan=True)}
    else:
        ids={c.train[j]['image_id'] for j in c.fit[a.stage]}
        ids.update(r['image_id'] for rows in c.val.values() for r in rows)
    missing=[i for i in ids if not (a.images/('COCO_train2014_%012d.jpg'%i)).is_file()]
    require(not missing,f'missing {len(missing)} images, e.g. {missing[:3]}')
    net=Net(a.base,a.spm).to('cuda')
    return net,c


def loader(a,ds,size):
    return DataLoader(ds,batch_size=size,shuffle=False,drop_last=False,num_workers=a.workers,
                      pin_memory=True,generator=torch.Generator().manual_seed(93000))


def move(b,device='cuda'):
    return {k:(v.to(device,non_blocking=True) if torch.is_tensor(v) else v) for k,v in b.items()}


def forward(a,net,x,recompute=False):
    # Keep a single connected graph for all pairs in the effective batch.
    def part(im,text,wh):
        with torch.autocast(im.device.type,dtype=torch.bfloat16,enabled=a.precision=='bf16'):
            return net(im,text,wh)
    chunks=[]
    for start in range(0,len(x['image']),a.micro):
        s=slice(start,start+a.micro)
        args=x['image'][s],x['text'][s],x['wh'][s]
        chunks.append(checkpoint(part,*args,use_reentrant=False) if recompute else part(*args))
    out={k:torch.cat([o[k] for o in chunks]) for k in chunks[0]}
    if recompute:
        out['readouts']=[(o['spatial'],o['v']) for o in chunks]
    return out


def counts(rows):
    w=[r['w'] for r in rows]
    images=len({r['image'] for r in rows})
    space=sum(t>=.6 for t in w)
    value=sum(1-t>=.6 for t in w)
    return dict(eligible=len(w),images=images,space=space,value=value,
                mean_space=sum(w)/len(w) if w else None,
                passed=len(w)>=50 and images>=40 and min(space,value)>=10)


def evidence(e,x):
    return [dict(image=int(x['id'][i]),row=int(x['row'][i]),query=int(x['query'][i]),
                 teacher_row=int(x['row'][t]),teacher_query=int(x['query'][t]),w=w,j=j)
            for i,t,w,j in zip(e['q'].tolist(),e['t'].tolist(),e['w'].tolist(),e['j'].tolist())]


@torch.no_grad()
def scan(a,net,c):
    net.eval()
    spec=c.schedule('pilot',scan=True)
    ds=Samples(c,a.images,spec)
    rows=[]
    start=time.monotonic()
    for b in loader(a,ds,a.micro):
        x=move(b)
        e=exchanges(net,forward(a,net,x),x)
        rows.extend(evidence(e,b))
    report=dict(protocol=protocol(a),summary=counts(rows),rows=rows,n_images=512,n_pairs=1024,
                seconds=time.monotonic()-start,optimizer_steps=0)
    save(a.out/'scan.json',report)
    print(report['summary'],flush=True)


def checked_scan(a):
    report=json.loads(a.scan.read_bytes())
    require(report['protocol']==protocol(a) and report['optimizer_steps']==0 and
            report['n_pairs']==1024 and report['n_images']==512,'scan provenance')
    stats=counts(report['rows'])
    require(stats==report['summary'] and stats['passed'],'insufficient training support, stop')
    return stats['mean_space']


def groups(net):
    result={}
    for k,p in net.named_parameters():
        if not p.requires_grad:
            continue
        kind='adapter' if k.startswith('lora.') else 'fusion'
        lr=5e-5 if kind=='adapter' else 2e-4
        wd=0. if p.ndim<2 else .01
        result.setdefault((lr,wd),[]).append(p)
    return [dict(params=params,lr=lr,peak=lr,weight_decay=wd) for (lr,wd),params in result.items()]


def factor(step,total):
    warm=math.ceil(total*.05)
    require(1<=step<=total,'step')
    if step<=warm:
        return step/warm
    return .55+.45*math.cos(math.pi*(step-warm)/(total-warm))


def identity(a):
    return dict(protocol=protocol(a),stage=a.stage,seed=a.seed,arm=a.arm,scan=sha(a.scan))


def recover(state,net,optimizer,ident,steps):
    require(state['identity']==ident and state['step']==state['epoch']*steps,'resume mismatch')
    net.restore(state['delta'])
    optimizer.load_state_dict(state['optimizer'])
    return state['epoch']


def update(a,net,x,optimizer,fixed,step,total):
    optimizer.zero_grad(set_to_none=True)
    for g in optimizer.param_groups:
        g['lr']=g['peak']*factor(step,total)
    o=forward(a,net,x,recompute=True)
    base=base_loss(o,x)
    e=exchanges(net,o,x)
    cross=extra(net,a.arm,o,x,e,fixed)
    loss=base+.25*cross
    require(torch.isfinite(loss),'invalid loss')
    stats=gradients(base,cross,o) if step==1 or step%100==0 else {}
    loss.backward()
    norm=torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
    optimizer.step()
    return dict(step=step,base=float(base.detach()),cross=float(cross.detach()),
                norm=float(norm),grads=stats,eligible=len(e['q'])),e


@torch.no_grad()
def predict(a,net,c):
    net.eval()
    result={}
    for k in VAL:
        batches=[]
        for b in loader(a,Samples(c,a.images,split=k),a.micro):
            o=forward(a,net,move(b))
            batches.append(dict(gt=b['gt'],row=b['row'],box=o['box'].cpu(),coarse=o['coarse'].cpu()))
        result[k]={key:torch.cat([v[key] for v in batches]) for key in batches[0]}
    return result


def validate(a,net,c,refs,state):
    start=time.monotonic()
    pred=predict(a,net,c)
    elapsed=time.monotonic()-start
    result=summary(c,refs,pred)
    result['sentences_per_second_including_io']=sum(len(c.val[k]) for k in VAL)/elapsed
    result['paired_vs_91']=interval(c,pred,refs)
    result.update(identity=state['identity'],epoch=state['epoch'],schedule=state['schedule'])
    prefix='val'+str(state['epoch'])
    save(a.out/(prefix+'.pt'),dict(identity=state['identity'],epoch=state['epoch'],
                                   schedule=state['schedule'],pred=pred))
    save(a.out/(prefix+'.json'),result)
    print(result['macro'],flush=True)


def fit(a,net,c,fixed):
    ident=identity(a)
    refs={k:reference(a,c,k) for k in VAL}
    epochs=2 if a.stage=='pilot' else 8
    steps=(len(c.fit[a.stage])+31)//32
    optimizer=torch.optim.AdamW(groups(net))
    path=a.out/'latest.pt'
    start=0
    if a.resume:
        state=read_weights(path)
        start=recover(state,net,optimizer,ident,steps)
        require(start<=a.until,'already past requested boundary')
        if start in (2,4,8) and not (a.out/f'val{start}.json').exists():
            validate(a,net,c,refs,state)
            return
        if start==a.until:
            return
    schedule=[] if not start else state['schedule']
    for epoch in range(start+1,a.until+1):
        spec=c.schedule(a.stage,epoch-1,a.seed)
        schedule.append(hashlib.sha256(json.dumps(spec).encode()).hexdigest())
        tic=time.monotonic()
        net.train()
        net.edge.eval()
        torch.cuda.reset_peak_memory_stats()
        log=a.out/f'epoch{epoch}.jsonl'
        n=0
        total_pairs=moved=changed=0
        with log.open('w',encoding='utf8') as f:
            for n,b in enumerate(loader(a,Samples(c,a.images,spec),32),1):
                step=(epoch-1)*steps+n
                stats,e=update(a,net,move(b),optimizer,fixed,step,steps*epochs)
                stats.update(seconds=time.monotonic()-tic,peak_bytes=torch.cuda.max_memory_allocated())
                if n==1 or n%100==0 or n==steps:
                    print(epoch,n,stats,flush=True)
                stats['pairs']=evidence(e,b)
                if a.arm=='S':
                    w=e['w']
                    total_pairs+=len(w)
                    moved+=len(w) if len(w)>1 else 0
                    changed+=int((w.roll(1)!=w).sum())
                f.write(json.dumps(stats,allow_nan=False)+'\n')
        require(n==steps,'epoch length')
        if a.arm=='S':
            save(a.out/f'shuffle{epoch}.json',dict(eligible=total_pairs,
                 moved=moved/max(1,total_pairs),changed=changed/max(1,total_pairs)))
        state=dict(identity=ident,epoch=epoch,step=epoch*steps,delta=net.delta(),
                   optimizer=optimizer.state_dict(),schedule=schedule)
        save(path,state)
        if epoch==a.until:
            validate(a,net,c,refs,state)
    print('Stage ended. No automatic continuation.',flush=True)


def compare(a):
    x,y=read_weights(a.left),read_weights(a.right)
    ix,iy=x['identity'].copy(),y['identity'].copy()
    arms=ix.pop('arm'),iy.pop('arm')
    require(ix==iy and x['epoch']==y['epoch'] and x['schedule']==y['schedule'],'unmatched runs')
    c=Corpus(a)
    refs={k:reference(a,c,k) for k in VAL}
    first,second=[summary(c,refs,z['pred']) for z in (x,y)]
    if arms[0]=='F' and arms[1] in ('B','E'):
        require(ix['stage']=='pilot' or x['epoch'] in (2,4,8),'milestone')
    report=dict(arms=arms,epoch=x['epoch'],left=first,right=second,
                left_minus_right=interval(c,x['pred'],y['pred']))
    if arms[0]=='F' and ix['stage']=='pilot':
        changes={k:first['splits'][k]['acc50']-first['splits'][k]['old50'] for k in VAL}
        core=first['macro']
        report['pilot_checks']=dict(gain_vs_91=core['gain']>=.4,
            both_harder_splits_up=min(changes[k] for k in VAL[1:])>0,
            split_floor=min(changes.values())>=-.15,acc75_floor=core['acc75']>=75.89731082253218-.2)
        diff=report['left_minus_right']
        if arms[1]=='B':
            report['pilot_checks'].update(gain_vs_B=diff['gain']>=.2,ci_vs_B=diff['ci95'][0]>0)
        elif arms[1]=='E':
            report['pilot_checks'].update(gain_vs_E=diff['gain']>=.1)
        else:
            report['simple_control_gap_at_least_015']=diff['gain']>=.15
    save(a.out,report)
    print(report['left_minus_right'])


def execute(a):
    if a.mode=='compare':
        compare(a)
        return
    if a.mode=='fit':
        fixed=checked_scan(a)
        require(a.until==2 if a.stage=='pilot' else a.until in (2,4,8),'stage boundary')
        if a.until>2:
            require(a.resume,'full stages require earlier checks')
        if a.resume:
            s=read_weights(a.out/'latest.pt')
            require(s['identity']==identity(a) and s['epoch']>={2:0,4:2,8:4}[a.until],'resume boundary')
    if not getattr(a,'resume',False):
        require(not a.out.exists(),'use a fresh output directory')
    net,c=setup(a)
    a.out.mkdir(parents=True,exist_ok=getattr(a,'resume',False))
    if a.mode=='scan':
        scan(a,net,c)
    else:
        fit(a,net,c,fixed)
