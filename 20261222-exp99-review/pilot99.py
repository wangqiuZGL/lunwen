"""Isolated 96-P matched experiment. Never starts without explicit subcommand.
All I/O is local. No test partition, cloud SDK or implicit downloads.
"""
import argparse,hashlib,json,sys,os,shutil
from pathlib import Path
from types import SimpleNamespace
import torch
from torch.nn import functional as F
D=Path(__file__).resolve().parent
ROOT=D.parent
APP=ROOT/'20261221-exp96/app'
sys.path.insert(0,str(APP))
from model96 import PooledGround,pooled_loss
from mass_loss import loss99
from data95 import Corpus, Samples, VAL, PIN, load_image
from helpers import sha,require
import train as loop
from smoke import batch
from hard_pairs import HardSamples,hard_batch,hard_objective

read=lambda p:json.loads(Path(p).read_bytes())
digest=lambda x:hashlib.sha256(json.dumps(x).encode()).hexdigest()
def objective(branch,out,b,arm):
    if arm=='A' or branch=='reference':
        return pooled_loss(out,b,arm)
    if branch=='mass':
        return loss99(out,b,arm)
    if branch=='hard':
        return hard_objective(out,b,arm)
    require(branch=='rank','unknown variant')
    base,metrics=pooled_loss(out,b,arm)
    m=int(b['count'])
    if not m:return base,metrics
    # Same extra coefficient as mass, applied to the original region score ranking.
    a=b['mask'][:m].reshape(-1,2,2,784)
    own=(a-a.flip(1)).clamp_min(0)
    weights=own/own.sum(-1,keepdim=True).clamp_min(1.e-6)
    margin=((weights-weights.flip(1))*out[2][:m].reshape_as(weights)).sum(-1)
    ok=(own.sum(-1)>.05).all(-1).all(-1)
    extra=(F.softplus(1-margin).mean((1,2))*ok).sum()/ok.sum().clamp_min(1)
    return base+.125*extra,metrics

def source_lock(branch,plan):
    hashes={n:sha(APP/n) for n in plan['sources']}
    require(hashes==plan['sources'],'96-P source changed')
    local={n:sha(D/n) for n in ('mass_loss.py','pilot99.py','protocol99.json','hard_pairs.py')}
    return digest([branch,hashes,local,PIN,torch.__version__])

def verify_data(c,images,strict):
    wanted={}
    for j in c.fit['pilot']:
        t=c.train[j];wanted[t['image_id']]=t
    require(len(wanted)==4880,'pilot coverage')
    for k in VAL:
        for t in c.val[k]:wanted[t['image_id']]=t
    require(len(wanted)==7446,'train/validation union')
    paths={i:images/f'COCO_train2014_{i:012d}.jpg' for i in wanted}
    missing=[i for i,path in paths.items() if not path.is_file()]
    loop.log('required images',len(paths),'missing',len(missing))
    if strict:
        require(not missing,'missing input images, stopped before GPU use')
        from PIL import Image
        for i,path in paths.items():
            with Image.open(path) as raw:
                im=raw.convert('RGB')
                require(im.size==(wanted[i]['width'],wanted[i]['height']),'image size')
                require(hashlib.sha256(str(im.size).encode()+im.tobytes()).hexdigest()==c.rgb[i],'RGB mismatch')
    return len(missing)

def prepare(args):
    if not __debug__:raise RuntimeError('Do not use python -O')
    torch.set_num_threads(2)
    plan=read(D/'protocol99.json')
    lock=source_lock(args.branch,plan)
    c=Corpus(SimpleNamespace(assets=args.assets,indices=args.indices))
    for e,expected in enumerate(plan['schedules']):
        rows=c.schedule('pilot',epoch=e,seed=95001)
        require(len(rows)==22710 and digest(rows)==expected,'different schedule')
    require(len(plan['schedules'])==10 and {k:len(c.idx[k]) for k in VAL}==plan['val_sizes'],'validation mismatch')
    require(sha(args.base/'beit3_base_indomain_patch16_224.pth')==plan['base'],'initial checkpoint')
    require(sha(args.base/'beit3.spm')==plan['spm'],'tokenizer')
    missing=verify_data(c,args.images,args.mode in ('probe','train','images'))
    loop.log('source and sampling checks passed',lock,'ready for image checks' if missing else 'all paths present')
    return c,plan,lock

def checkpoint_test(net,c,args):
    dataset=loop.Samples(c,args.images,spec=c.schedule('pilot',epoch=0,seed=95001))
    b=next(iter(torch.utils.data.DataLoader(dataset,batch_size=32)))
    x=loop.batch(b)
    require(x['count']==16,'unexpected pair count')
    with torch.autocast('cuda',torch.bfloat16):
        out=net(x['image'],x['text'],x['wh'])
    loss,terms=objective(args.branch,out,x,'P')
    loss.backward()
    gn=torch.nn.utils.clip_grad_norm_(net.parameters(),1,error_if_nonfinite=True)
    require(torch.isfinite(terms).all() and gn>0,'loss check')
    for p in (net.encoder.lora['beit3_encoder_layers_0_self_attn_v_proj_A'].up.weight,
              net.log_scale,net.visu_proj.weight,net.bbox_embed[-1].weight,net.edge.delta.weight):
        require(p.grad is not None and p.grad.abs().max()>0,'gradient path missing')
    net.zero_grad(set_to_none=True)
    loop.log('probe',args.branch,float(loss),float(gn),'reserved GiB',torch.cuda.max_memory_reserved()/2**30)

def run(args):
    c,plan,lock=prepare(args)
    if args.mode in ('cpu','images'):return
    require(torch.cuda.is_available() and torch.cuda.is_bf16_supported(),'BF16 CUDA required')
    require(torch.__version__.split('+')[0]=='2.0.0','match 96-P environment')
    torch.backends.cuda.matmul.allow_tf32=True
    torch.manual_seed(95001)
    loop.images=args.images
    loop.Samples,loop.batch=(HardSamples,hard_batch) if args.branch=='hard' else (Samples,batch)
    net=PooledGround(args.base).cuda()
    require(sum(p.numel() for p in net.parameters())==8276359,'model changed')
    checkpoint_test(net,c,args)
    if args.mode=='probe':return
    require(args.mode=='train' and args.branch!='reference','no baseline retraining')
    require(args.until in (2,6,10),'explicit --until required')
    dest=args.output/('exp99_'+args.branch)
    dest.mkdir(parents=True,exist_ok=True)
    require(shutil.disk_usage(dest).free>1024**3,'disk space')
    # The old loop writes relative to its working directory. Isolate all outputs.
    os.chdir(dest)
    p=Path('P')
    p.mkdir(exist_ok=True)
    cp=p/'last.pt'
    import fcntl
    guard=open('lock','a')
    fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
    loop.loss=lambda out,b,arm:objective(args.branch,out,b,arm)
    opt=torch.optim.AdamW(net.parameters(),lr=.0002,weight_decay=.01)
    start=0
    def evaluate(epoch):
        if epoch not in (2,6,10):return True
        if not all((p/f'val{epoch}.{ext}').exists() for ext in ('json','pt')):
            loop.validate(net,c,'P',epoch)
        current=read(p/f'val{epoch}.json')['macro']
        delta={k:current[k]-plan['baseline'][str(epoch)][k] for k in current}
        loop.write(delta,p/f'delta{epoch}.json')
        loop.log('delta relative to P',epoch,delta)
        if epoch==10:loop.save(net.state_dict(),p/'model10.pt')
        return not (epoch==6 and delta['acc50']<-.5)
    if cp.exists():
        old=torch.load(cp,map_location='cpu',weights_only=True)
        require(old['lock']==lock and old['branch']==args.branch,'wrong run')
        net.load_state_dict(old['net'],strict=True)
        opt.load_state_dict(old['opt'])
        start=old['epoch']
        require(1<=start<=args.until and int(opt.state[net.log_scale]['step'].item())==710*start,'bad resume')
        require(old['stats']['schedule']==plan['schedules'][start-1],'schedule changed')
        loop.write(old['stats'],p/f'train{start}.json')
        if not evaluate(start):return
    else:require(not any(p.iterdir()),'refuse to overwrite prior run')
    for e in range(start+1,args.until+1):
        torch.manual_seed(95001+e)
        stats=loop.train_epoch(net,opt,c,'P',e,32)
        require(stats['schedule']==plan['schedules'][e-1],'schedule changed')
        loop.save(dict(lock=lock,branch=args.branch,epoch=e,net=net.state_dict(),opt=opt.state_dict(),stats=stats),cp)
        loop.write(stats,p/f'train{e}.json')
        if not evaluate(e):
            loop.log('stopped by epoch-6 criterion')
            break
    loop.log('end',args.branch,'latest',e if start<args.until else start)

def cli():
    parser=argparse.ArgumentParser()
    parser.add_argument('mode',choices=('cpu','images','probe','train'))
    parser.add_argument('--branch',choices=('mass','rank','hard','reference'),default='mass')
    parser.add_argument('--until',type=int,choices=(2,6,10))
    for name,default in dict(assets=ROOT/'20261218-full90/app',indices=ROOT/'20261220-exp92',
        base=ROOT.parent/'tmp/cpu97',images=ROOT.parent/'tmp/scan99-images',output=D/'runs').items():
        parser.add_argument('--'+name,type=lambda x:Path(x).resolve(),default=default.resolve())
    args=parser.parse_args()
    if args.mode=='train' and (args.until is None or args.branch=='reference'):parser.error('set --until and select mass or rank')
    run(args)
if __name__=='__main__':cli()
