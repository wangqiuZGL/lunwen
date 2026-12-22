"""Single-arm pilot. GPU training requires both explicit flag and real hardware."""
from pathlib import Path
import argparse, hashlib, json, time, sys, shutil
import torch
import train as loop
from scan import cfg, base, images, Corpus, Samples, sha
from model96 import PooledGround, pooled_loss
from smoke import batch
from train import log, save, write

P=Path('P')
read=lambda f:json.loads(Path(f).read_bytes())

def check():
    assert Path.cwd()==Path(__file__).resolve().parent
    plan=read('protocol96.json')
    assert all(sha(k)==v for k,v in plan['sources'].items())
    cpu=read('cpu_pass.json')
    assert cpu['cpu']=='pass' and all(sha(k)==v for k,v in cpu['files'].items())
    assert all(Path(k+'.exit').read_text().strip()=='0' for k in ('images','small','cpu'))
    assert read('image_pass.json')==dict(checked=7446,sha256=sha('images96.json'))
    for k in ('A','C'):
        for i,digest in enumerate(plan['schedules'],1):
            assert read(Path('/root/exp95')/k/f'train{i}.json')['schedule']==digest
    assert len(plan['schedules'])==10
    assert all(sha(k)==v for k,v in read('code96.json').items())
    assert shutil.disk_usage('.').free>1024**3
    return plan

def check_schedules(c,plan):
    for i,digest in enumerate(plan['schedules']):
        spec=c.schedule('pilot',epoch=i,seed=95001)
        assert len(spec)==22710 and hashlib.sha256(json.dumps(spec).encode()).hexdigest()==digest
    for split,size in plan['val_sizes'].items():
        assert len(c.idx[split])==size
    log('all ten schedules match 95-C')

def probe(net,c):
    import itertools
    b=next(iter(torch.utils.data.DataLoader(Samples(c,images,spec=c.schedule('pilot',epoch=0,seed=95001)),batch_size=32)))
    x=batch(b)
    assert x['count']==16
    with torch.autocast('cuda',torch.bfloat16):
        out=net(x['image'],x['text'],x['wh'])
    v,terms=pooled_loss(out,x,'P')
    v.backward()
    grad=torch.nn.utils.clip_grad_norm_(net.parameters(),1,error_if_nonfinite=True)
    assert torch.isfinite(v) and torch.isfinite(terms).all() and grad>0
    for param in (net.encoder.lora['beit3_encoder_layers_0_self_attn_v_proj_A'].up.weight,net.log_scale,net.visu_proj.weight,net.bbox_embed[-1].weight,net.edge.delta.weight):
        assert param.grad is not None and param.grad.abs().max()>0
    log('probe only',float(v),float(grad),'GiB',torch.cuda.max_memory_reserved()/2**30)
    net.zero_grad(set_to_none=True)

def restore(net,opt,path,lock):
    state=torch.load(path,map_location='cpu',weights_only=True)
    assert state['arm']=='P' and state['lock']==lock and 1<=state['epoch']<=10
    net.load_state_dict(state['net'],strict=True)
    opt.load_state_dict(state['opt'])
    epoch=state['epoch']
    assert int(opt.state[net.log_scale]['step'].item())==epoch*710
    return epoch,state['stats']

def validate_if_needed(net,c,e):
    if e not in (2,6,10):return
    if not (P/f'model{e}.pt').exists():save(net.state_dict(),P/f'model{e}.pt')
    if not all((P/f'val{e}.{suffix}').exists() for suffix in ('pt','json')):
        loop.validate(net,c,'P',e)

def run(mode):
    plan=check()
    if mode=='check':
        print('verified CPU evidence, original sources and protocol')
        return
    assert torch.cuda.is_available() and torch.cuda.is_bf16_supported(), 'GPU with BF16 required'
    assert torch.__version__.split('+')[0]=='2.0.0','match the original torch environment'
    log('device',torch.cuda.get_device_name(0),'mode',mode)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=True
    torch.manual_seed(95001)
    c=Corpus(cfg)
    check_schedules(c,plan)
    net=PooledGround(base).cuda()
    assert sum(p.numel() for p in net.parameters())==8276359
    probe(net,c)
    if mode=='probe':return
    # Reuse unmodified 95 training and validation routines with the one-box loss adapter.
    loop.loss=pooled_loss
    opt=torch.optim.AdamW(net.parameters(),lr=.0002,weight_decay=.01)
    P.mkdir(exist_ok=True)
    lock=sha('code96.json')
    cp=P/'last.pt'
    start=0
    if cp.exists():
        start,stats=restore(net,opt,cp,lock)
        assert stats['schedule']==plan['schedules'][start-1]
        write(stats,P/f'train{start}.json')
        log('resume',start)
        validate_if_needed(net,c,start)
    else:
        assert not any(P.iterdir()), 'untracked outputs present'
    for e in range(start+1,11):
        torch.manual_seed(95001+e)
        stats=loop.train_epoch(net,opt,c,'P',e,32)
        assert stats['schedule']==plan['schedules'][e-1]
        save(dict(net=net.state_dict(),opt=opt.state_dict(),arm='P',lock=lock,epoch=e,stats=stats),cp)
        write(stats,P/f'train{e}.json')
        log('checkpoint P',e)
        validate_if_needed(net,c,e)
    log('DONE P')

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('mode',choices=['check','probe','train'])
    run(parser.parse_args().mode)
