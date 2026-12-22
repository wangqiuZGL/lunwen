"""Single-arm pilot. GPU training requires both explicit flag and real hardware."""
from pathlib import Path
import argparse, hashlib, json, time, sys, shutil
import torch
import train as loop
from scan import cfg, base, images, Corpus, Samples, sha
from model96 import PooledGround
from smoke import batch
from train import log, save, write

from loss97 import ARMS,Loss97
from types import SimpleNamespace
if Path('inputs').is_dir():
    cfg=SimpleNamespace(assets=Path('inputs/assets'),indices=Path('inputs'))
if Path('base/beit3_base_indomain_patch16_224.pth').is_file():base=Path('base')
if Path('images').is_dir():images=Path('images')
loop.images=images
read=lambda f:json.loads(Path(f).read_bytes())

def check():
    assert Path.cwd()==Path(__file__).resolve().parent
    plan=read('protocol96.json')
    assert __debug__ and not sys.flags.optimize
    for k,v in read('code97.json').items():
        assert sha(k)==v,k
    for i,digest in enumerate(plan['schedules'],1):
        assert read(Path('reference')/f'train{i}.json')['schedule']==digest
    assert len(plan['schedules'])==10
    assert shutil.disk_usage('.').free>1024**3
    return plan

def check_schedules(c,plan):
    for i,digest in enumerate(plan['schedules']):
        spec=c.schedule('pilot',epoch=i,seed=95001)
        assert len(spec)==22710 and hashlib.sha256(json.dumps(spec).encode()).hexdigest()==digest
    for split,size in plan['val_sizes'].items():
        assert len(c.idx[split])==size
    log('all ten schedules match 95-C')

def probe(net,c,criterion,arm):

    b=next(iter(torch.utils.data.DataLoader(Samples(c,images,spec=c.schedule('pilot',epoch=0,seed=95001)),batch_size=32)))
    x=batch(b)
    assert x['count']==16
    with torch.autocast('cuda',torch.bfloat16):
        out=net(x['image'],x['text'],x['wh'])
    v,terms=criterion(out,x,arm)
    assert criterion.n==1 and torch.isfinite(criterion.total).all()
    v.backward()
    grad=torch.nn.utils.clip_grad_norm_(net.parameters(),1,error_if_nonfinite=True)
    assert torch.isfinite(v) and torch.isfinite(terms).all() and grad>0
    for param in (net.encoder.lora['beit3_encoder_layers_0_self_attn_v_proj_A'].up.weight,net.log_scale,net.visu_proj.weight,net.bbox_embed[-1].weight,net.edge.delta.weight):
        assert param.grad is not None and param.grad.abs().max()>0
    log('probe only',float(v),float(grad),'GiB',torch.cuda.max_memory_reserved()/2**30)
    net.zero_grad(set_to_none=True)

def restore(net,opt,path,lock,arm):
    state=torch.load(path,map_location='cpu',weights_only=True)
    assert state['arm']==arm and state['lock']==lock and 1<=state['epoch']<=10
    net.load_state_dict(state['net'],strict=True)
    opt.load_state_dict(state['opt'])
    epoch=state['epoch']
    assert int(opt.state[net.log_scale]['step'].item())==epoch*710
    return epoch,state['stats']

def validate_if_needed(net,c,e,arm):
    P=Path(arm)
    if e not in (2,6,10):return
    if not (P/f'model{e}.pt').exists():save(net.state_dict(),P/f'model{e}.pt')
    if not all((P/f'val{e}.{suffix}').exists() for suffix in ('pt','json')):
        loop.validate(net,c,arm,e)

def run(mode,arm):
    if not __debug__:raise RuntimeError('assertions required')
    P=Path(arm)
    plan=check()
    if mode=='check':
        print('verified code, reference and protocol')
        return
    import check_images97
    assert read('image_pass.json')==dict(checked=7446,sha256=sha('images96.json'))
    assert torch.cuda.is_available() and torch.cuda.is_bf16_supported(), 'GPU with BF16 required'
    assert torch.__version__.split('+')[0]=='2.0.0','match the original torch environment'
    log('device',torch.cuda.get_device_name(0),'mode',mode)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=True
    torch.manual_seed(95001)
    c=Corpus(cfg)
    check_schedules(c,plan)
    from rival97 import RivalGround
    cls=RivalGround if arm in ('Q','U') else PooledGround
    net=cls(base).cuda()
    assert sum(p.numel() for p in net.parameters())==8276359
    criterion=Loss97(net)
    probe(net,c,criterion,arm)
    if mode=='probe':return
    # Reuse unmodified 95 training and validation routines with the one-box loss adapter.
    loop.loss=criterion
    opt=torch.optim.AdamW(net.parameters(),lr=.0002,weight_decay=.01)
    P.mkdir(exist_ok=True)
    lock=sha('code97.json')
    cp=P/'last.pt'
    start=0
    if cp.exists():
        start,stats=restore(net,opt,cp,lock,arm)
        assert stats['schedule']==plan['schedules'][start-1]
        write(stats,P/f'train{start}.json')
        log('resume',start)
        validate_if_needed(net,c,start,arm)
    else:
        assert not any(P.iterdir()), 'untracked outputs present'
    for e in range(start+1,11):
        torch.manual_seed(95001+e)
        criterion.reset()
        stats=loop.train_epoch(net,opt,c,arm,e,32)
        stats['aux97']=criterion.report()
        log('aux97',arm,stats['aux97'])
        assert stats['schedule']==plan['schedules'][e-1]
        save(dict(net=net.state_dict(),opt=opt.state_dict(),arm=arm,lock=lock,epoch=e,stats=stats),cp)
        write(stats,P/f'train{e}.json')
        log('checkpoint',arm,e)
        validate_if_needed(net,c,e,arm)
    log('DONE',arm)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('mode',choices=['check','probe','train'])
    parser.add_argument('--arm',choices=ARMS,required=True)
    args=parser.parse_args()
    run(args.mode,args.arm)
