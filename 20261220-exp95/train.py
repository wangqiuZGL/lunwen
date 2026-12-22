from smoke import *
from datetime import datetime, timezone, timedelta
import gc, math, os, hashlib
from statistics import mean

def log(*args):
    print(datetime.now(timezone(timedelta(hours=8))).strftime('%Y-%m-%d %H:%M:%S'),*args,flush=True)

def save(obj,path):
    tmp=str(path)+'.tmp'
    torch.save(obj,tmp)
    os.replace(tmp,path)

def write(d,path):
    tmp=Path(str(path)+'.tmp')
    tmp.write_text(json.dumps(d,indent=2))
    tmp.replace(path)

def loader(ds,size):
    return torch.utils.data.DataLoader(ds,batch_size=size,num_workers=8,pin_memory=True,prefetch_factor=2)

@torch.no_grad()
def validate(net,c,arm,e):
    net.eval()
    pred={}
    scores={}
    t=time.monotonic()
    for k in VAL:
        rows=[]
        for b in loader(Samples(c,images,split=k),32):
            with torch.autocast('cuda',torch.bfloat16):
                boxes,final,_=net(b['image'].cuda(non_blocking=True),b['text'],b['wh'].cuda(non_blocking=True))
            rows.append((b['row'],b['id'],b['gt'],final.cpu(),boxes[-1].cpu()))
        d=dict(zip(('row','id','gt','box','coarse'),[torch.cat(u) for u in zip(*rows)]))
        assert c.idx[k]==d['row'].tolist() and torch.isfinite(d['box']).all()
        pred[k]=d
        z=overlap(d['box'],d['gt'])
        scores[k]=dict(n=len(z),acc50=float((z>=.5).double().mean()*100),acc75=float((z>=.75).double().mean()*100),miou=float(z.double().mean()*100))
        log('val',arm,e,k,scores[k],round(time.monotonic()-t,1))
    macro={name:mean(s[name] for s in scores.values()) for name in ('acc50','acc75','miou')}
    save(pred,f'{arm}/val{e}.pt')
    write(dict(splits=scores,macro=macro),f'{arm}/val{e}.json')
    log('RESULT',arm,e,macro)

def train_epoch(net,opt,c,arm,e,micro):
    net.train()
    spec=c.schedule('pilot',epoch=e-1,seed=95001)
    ident=hashlib.sha256(json.dumps(spec).encode()).hexdigest()
    log('begin',arm,e,'batch 32 micro',micro,'schedule',ident)
    ds=Samples(c,images,spec=spec)
    assert len(ds)==22710
    t=time.monotonic()
    total=torch.zeros(6,device='cuda')
    for i,b in enumerate(loader(ds,32),1):
        count=len(b['text'])
        assert int(b['paired'].sum())<=16
        step=(e-1)*710+i
        lr=.0002*min(1,step/355)*(.1 if step>5680 else 1)
        for g in opt.param_groups:g['lr']=lr
        opt.zero_grad(set_to_none=True)
        for j in range(0,count,micro):
            x=batch({k:v[j:j+micro] for k,v in b.items()})
            with torch.autocast('cuda',torch.bfloat16):
                out=net(x['image'],x['text'],x['wh'])
            main,_=loss(out,x,'A')
            entire,aux=loss(out,x,arm)
            val=(main*(len(x['text'])/count))+(entire-main)
            val.backward()
            total[:2]+=torch.stack([val.detach(),main.detach()*len(x['text'])/count])
            total[2:]+=aux
            del out,val,main,entire,x
        gn=torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        if i in (1,20,50,710) or i%100==0:
            torch.cuda.synchronize()
            first=opt.state[net.log_scale]['step'].item()
            assert int(first)==step and torch.isfinite(total).all()
            log('TRAIN',arm,'epoch',e,'batch',i,'step',step,'lr',round(lr,8),'loss/main/rank/switch/edge/rate',[round(x,5) for x in (total/i).tolist()],'gn',round(gn.item(),3),'GiB',round(torch.cuda.max_memory_reserved()/2**30,2),'sec',round(time.monotonic()-t,2))
    assert i==710
    return dict(schedule=ident,stats=(total/i).tolist(),seconds=time.monotonic()-t)

def run(arms):
    info=check()
    assert Path('smoke.exit').read_text().strip()=='0'
    assert all(sha(k)==v for k,v in json.loads(Path('smoke.json').read_bytes()).items())
    fingerprint={str(k):sha(k) for k in sorted(Path('.').glob('*.py'))}
    log('PILOT',info,arms)
    c=Corpus(cfg)
    net=build()
    init={k:v.detach().cpu().clone() for k,v in net.state_dict().items()}
    log('parameters',sum(v.numel() for v in net.parameters()))
    micro=16 if Path('micro16').exists() else 32
    for stop in (2,6,10):
        for arm in arms:
            p=Path(arm)
            p.mkdir(exist_ok=True)
            if (p/f'val{stop}.json').exists():continue
            cp=p/'last.pt'
            opt=torch.optim.AdamW(net.parameters(),lr=.0002,weight_decay=.01)
            start=0
            if cp.exists():
                state=torch.load(cp,map_location='cpu',weights_only=True)
                assert state['arm']==arm and state['files']==fingerprint
                net.load_state_dict(state['net'])
                opt.load_state_dict(state['opt'])
                start=state['epoch']
                del state
            else:net.load_state_dict(init)
            assert start<=stop
            for e in range(start+1,stop+1):
                torch.manual_seed(95001+e)
                try:
                    stats=train_epoch(net,opt,c,arm,e,micro)
                except torch.cuda.OutOfMemoryError:
                    if micro!=32:raise
                    log('OOM micro32, replay from last completed epoch with micro16')
                    Path('micro16').touch()
                    raise SystemExit(42)
                save(dict(net=net.state_dict(),opt=opt.state_dict(),arm=arm,files=fingerprint,epoch=e),cp)
                write(stats,p/f'train{e}.json')
                log('checkpoint',arm,e)
                if e in (2,6,10):save(net.state_dict(),p/f'model{e}.pt')
            validate(net,c,arm,stop)
            opt.zero_grad(set_to_none=True)
            del opt
            gc.collect()
            torch.cuda.empty_cache()
    log('DONE',arms)
if __name__=='__main__':
    run('AC')
