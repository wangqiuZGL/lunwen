"""Full training for 103. The parent supplies the original model, weights and immutable splits."""
import os,sys,hashlib,json,math,shutil,time,contextlib,fcntl
from data104 import T,D,source,read,digest,sha,VAL
from data95 import Samples
import torch
import run103
import train as loop
from model96 import pooled_loss
from smoke import batch
from train import save,write,log
from geometry95 import overlap
IM=D/'images'
OUT=D/'F104'
N=113701
BS=32
STEPS=math.ceil(N/BS)
EPOCHS=10
VAL_E=(2,6,10)
SEED=95001
def lr(step):
    assert 1<=step<=STEPS*EPOCHS
    return 2e-4*min(1.,step/(STEPS//2))*(.1 if step>8*STEPS else 1.)
def validate_lock():
    info=read(D/'lock.json')
    for p,h in info.items():assert sha(D/p)==h,p
    plan=read(D/'plan.json')
    assert sha(D/'images.json')==plan['registry']
    assert plan['steps']==STEPS==3554 and plan['train_samples']==N and plan['seed']==SEED
    assert plan['epochs']==EPOCHS and plan['total_updates']==STEPS*EPOCHS
    assert read(D/'masks.json')==dict(count=N,registry=plan['registry'])
    assert (D/'data.exit').read_text().strip()=='0' and (D/'mask.exit').read_text().strip()=='0'
    return plan,sha(D/'lock.json')
def schedule(c,e,plan):
    spec=c.schedule('full',epoch=e-1,seed=SEED)
    assert len(spec)==N and digest(spec)==plan['schedules'][e-1]
    return spec
def step_count(opt):
    state=list(opt.state.values())
    counts={int(s['step'].item()) for s in state}
    assert len(counts)==1 and len(state)==sum(len(g['params']) for g in opt.param_groups)
    return counts.pop()
def finite(state):
    for v in state.values():
        if torch.is_tensor(v):assert torch.isfinite(v).all()
def commit(net,opt,lock,e,i,total,sec,plan):
    assert step_count(opt)==(e-1)*STEPS+i
    stats=dict(epoch=e,batch=i,step=(e-1)*STEPS+i,seconds=sec,schedule=plan['schedules'][e-1],
               sums=total.detach().cpu().tolist(),lr=lr((e-1)*STEPS+i))
    assert all(math.isfinite(v) for v in stats['sums'])
    state=dict(arm='F104',lock=lock,net=net.state_dict(),opt=opt.state_dict(),stats=stats,
               cpu_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state())
    finite(state['net'])
    path=OUT/('epoch%02d.pt'%e if i==STEPS else 'slot%d.pt'%((i//500)%2))
    save(state,path)
    record=dict(path=path.name,sha256=sha(path),stats=stats,lock=lock)
    write(record,OUT/'latest.json')
    if i==STEPS:write(record,OUT/('epoch%02d.json'%e))
    log('CHECKPOINT',path.name,stats['step'],record['sha256'])
def restore(net,opt,lock,plan):
    ptr=read(OUT/'latest.json')
    path=OUT/ptr['path']
    assert path.parent==OUT and ptr['lock']==lock and sha(path)==ptr['sha256']
    state=torch.load(path,weights_only=True,map_location='cpu')
    assert state['arm']=='F104' and state['lock']==lock and state['stats']==ptr['stats']
    d=state['stats'];e=d['epoch'];i=d['batch']
    assert 1<=e<=EPOCHS and 1<=i<=STEPS and d['schedule']==plan['schedules'][e-1]
    net.load_state_dict(state['net'],strict=True)
    opt.load_state_dict(state['opt'])
    assert step_count(opt)==d['step']==(e-1)*STEPS+i
    assert opt.param_groups[0]['lr']==lr(d['step'])
    torch.set_rng_state(state['cpu_rng'])
    torch.cuda.set_rng_state(state['cuda_rng'])
    if i==STEPS:write(ptr,OUT/('epoch%02d.json'%e))
    log('RESTORED',d['step'],e,i)
    return d
def probe(net,c,plan):
    spec=schedule(c,1,plan)
    b=next(iter(torch.utils.data.DataLoader(Samples(c,IM,spec=spec[:BS]),batch_size=BS)))
    x=batch(b)
    assert x['count']==16
    net.train()
    with torch.autocast('cuda',torch.bfloat16):
        out=net(x['image'],x['text'],x['wh'])
    loss,terms=pooled_loss(out,x,'P')
    assert torch.isfinite(loss) and torch.isfinite(terms).all()
    loss.backward()
    gn=torch.nn.utils.clip_grad_norm_(net.parameters(),1,error_if_nonfinite=True)
    for p in (net.encoder.lora['beit3_encoder_layers_0_self_attn_v_proj_A'].up.weight,
              net.log_scale,net.visu_proj.weight,net.bbox_embed[-1].weight,net.edge.delta.weight):
        assert p.grad is not None and p.grad.abs().max()>0
    net.zero_grad(set_to_none=True)
    log('PROBE',float(loss.detach()),float(gn),'GiB',torch.cuda.max_memory_reserved()/2**30)
    return float(loss.detach())
def verify_val(c,e):
    pred=torch.load(OUT/f'val{e}.pt',map_location='cpu',weights_only=True)
    metrics=read(OUT/f'val{e}.json')
    assert set(pred)==set(VAL)
    for k in VAL:
        res=pred[k]
        assert res['row'].tolist()==c.idx[k] and res['id'].tolist()==[x['image_id'] for x in c.val[k]]
        assert torch.isfinite(res['box']).all()
        z=overlap(res['box'],res['gt'])
        for key,v in [('acc50',z>=.5),('acc75',z>=.75),('miou',z)]:
            assert abs(v.double().mean().item()*100-metrics['splits'][k][key])<1e-6
    for key in ('acc50','acc75','miou'):
        assert abs(sum(metrics['splits'][k][key] for k in VAL)/3-metrics['macro'][key])<1e-6
def finish(c,net,d):
    e=d['epoch']
    assert d['batch']==STEPS
    write(d,OUT/f'train{e}.json')
    if e in VAL_E:
        done=OUT/f'validation{e}.json'
        paths=[OUT/f'val{e}.pt',OUT/f'val{e}.json']
        if not done.exists():
            loop.images=IM
            loop.validate(net,c,OUT.name,e)
            verify_val(c,e)
            write({p.name:sha(p) for p in paths},done)
        else:
            assert read(done)=={p.name:sha(p) for p in paths}
            verify_val(c,e)
def train(c,net,opt,lock,plan,first_loss):
    d=None
    if (OUT/'latest.json').exists():
        d=restore(net,opt,lock,plan)
        if d['batch']==STEPS:
            finish(c,net,d)
    else:assert not any(OUT.iterdir()),'untracked previous run'
    start=1 if d is None else d['epoch']+int(d['batch']==STEPS)
    for e in range(start,EPOCHS+1):
        offset=d['batch'] if d and d['epoch']==e else 0
        sums=torch.tensor(d['sums'],device='cuda') if offset else torch.zeros(6,device='cuda')
        seconds=d['seconds'] if offset else 0
        if not offset:torch.manual_seed(SEED+e)
        spec=schedule(c,e,plan)
        net.train()
        loader=loop.loader(Samples(c,IM,spec=spec[offset*BS:]),BS)
        assert len(loader)==STEPS-offset
        log('BEGIN',e,offset,plan['schedules'][e-1])
        t=time.monotonic()
        for i,b in enumerate(loader,offset+1):
            step=(e-1)*STEPS+i
            x=batch(b)
            rows=spec[(i-1)*BS:i*BS]
            assert list(zip(b['row'].tolist(),b['query'].tolist(),b['paired'].tolist()))==rows
            assert len(rows)==(5 if i==STEPS else BS) and x['count']<=16
            for group in opt.param_groups:group['lr']=lr(step)
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',torch.bfloat16):
                out=net(x['image'],x['text'],x['wh'])
            base,_=pooled_loss(out,x,'A')
            total,aux=pooled_loss(out,x,'P')
            v=base+(total-base)
            v.backward()
            sums[:2]+=torch.stack([v.detach(),base.detach()])
            sums[2:]+=aux
            if step==1:assert abs(float(v.detach())-first_loss)<1e-4
            del out,base,total,v,x
            norm=torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            if i in (1,20,50,STEPS) or i%100==0:
                torch.cuda.synchronize()
                assert torch.isfinite(sums).all() and int(opt.state[net.log_scale]['step'].item())==step
                log('TRAIN',e,i,step,lr(step),'loss',round(float(sums[0])/i,6),'grad',round(float(norm),4),
                    'sec',round(seconds+time.monotonic()-t,2),'GiB',round(torch.cuda.max_memory_reserved()/2**30,2))
            if step==1 or i%500==0 or i==STEPS:
                commit(net,opt,lock,e,i,sums,seconds+time.monotonic()-t,plan)
                if step==1:
                    restore(net,opt,lock,plan)
                    log('first step round trip passed')
        assert i==STEPS
        finish(c,net,read(OUT/'latest.json')['stats'])
    assert step_count(opt)==35540
    log('DONE F104',step_count(opt))
def main():
    assert sys.argv[1:] in (['probe'],['train'])
    os.chdir(D)
    torch.set_num_threads(2)
    assert torch.cuda.is_available() and torch.cuda.is_bf16_supported() and torch.__version__.split('+')[0]=='2.0.0'
    torch.backends.cuda.matmul.allow_tf32=True
    plan,lock=validate_lock()
    assert shutil.disk_usage(D).free>5*2**30
    c=source()
    net=run103.build().cuda()
    assert sum(p.numel() for p in net.parameters())==8276359
    log('LOCK',lock,'device',torch.cuda.get_device_name(0),torch.__version__)
    first_loss=probe(net,c,plan)
    if sys.argv[1]=='probe':return
    assert read(D/'pixels.json')==dict(count=26973,registry=plan['registry'])
    OUT.mkdir(exist_ok=True)
    opt=torch.optim.AdamW(net.parameters(),lr=.0002,weight_decay=.01)
    train(c,net,opt,lock,plan,first_loss)
if __name__=='__main__':
    if not __debug__:raise RuntimeError()
    with (D/'run.lock').open('w') as fd:
        fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main()
