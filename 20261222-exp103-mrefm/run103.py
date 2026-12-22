"""Run only from the isolated exp103 bundle. No CUDA use in check mode."""
from pathlib import Path
from types import SimpleNamespace
import argparse,json,os,sys,gc,hashlib
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D/'app'))
import torch
import run96 as old
import train as loop
from helpers import sha
from data95 import Corpus
from model96 import PooledGround,pooled_loss
from PIL import Image
def read(p):return json.loads(p.read_bytes())
def build():
    torch.manual_seed(95001)
    net=PooledGround(D/'base')
    packed=torch.load(D/'init448.pt',map_location='cpu',weights_only=True)
    assert len(net.encoder.names)==491 and set(net.encoder.names)==set(packed['backbone'])
    assert set(net.state_dict())==set(packed['trainable'])
    if torch.__version__.split('+')[0]=='2.0.0':
        # Original 96-P runtime. Its four-query loss and auxiliary terms replay exactly.
        h=hashlib.sha256()
        for k,v in sorted(net.state_dict().items()):
            h.update(str((k,list(v.shape),str(v.dtype))).encode())
            h.update(v.detach().cpu().contiguous().numpy().tobytes())
            assert (packed['trainable'][k]-v).abs().max()<=1.5e-8,k
        assert h.hexdigest()=='b49335fde756c1c0d749ee435669fa0e4cb3f2247f36ec631110792d92a98441'
    else:
        assert all(torch.equal(packed['trainable'][k],v) for k,v in net.state_dict().items()),'different initialization'
    assert sum(p.numel() for p in net.parameters())==8276359
    with torch.no_grad():
        for key,name in net.encoder.names.items():
            v=packed['backbone'][key]
            dst=getattr(net.encoder,name)
            assert v.shape==dst.shape and v.dtype==dst.dtype and torch.isfinite(v).all()
            dst.copy_(v)
    return net
def image_check(root):
    registry=read(D/'app/images96.json')
    assert len(registry)==7446
    for i,digest in registry.items():
        p=root/('COCO_train2014_%012d.jpg'%int(i))
        with Image.open(p) as f:im=f.convert('RGB')
        assert hashlib.sha256(str(im.size).encode()+im.tobytes()).hexdigest()==digest,p
def run(mode,images):
    os.chdir(D)
    torch.set_num_threads(2)
    pins=read(D/'pins.json')
    for p,h in pins.items():assert sha(D/p)==h,p
    cpu=read(D/'cpu.json')
    assert pins['init448.pt']==cpu['file_sha256'] and cpu['optimizer_steps']==0 and cpu['expressions']==4
    plan=read(D/'app/protocol96.json')
    c=Corpus(SimpleNamespace(assets=D/'data',indices=D/'data'))
    old.check_schedules(c,plan)
    net=build()
    print('initialized',cpu['init']['loaded_sha256'],flush=True)
    if mode=='check':return
    image_check(images)
    if mode=='images':return
    assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    assert torch.__version__.split('+')[0]=='2.0.0','match 96-P'
    torch.backends.cuda.matmul.allow_tf32=True
    old.images=loop.images=images
    loop.loss=pooled_loss
    net.cuda()
    old.probe(net,c)
    if mode=='probe':return
    name='M103'
    out=D/name
    out.mkdir(exist_ok=True)
    lock=sha(D/'pins.json')
    cp=out/'last.pt'
    opt=torch.optim.AdamW(net.parameters(),lr=.0002,weight_decay=.01)
    start=0
    def record(e,stats):
        assert stats['schedule']==plan['schedules'][e-1]
        loop.write(stats,out/f'train{e}.json')
        if e in (2,6,10):
            if not all((out/f'val{e}.{x}').exists() for x in ('pt','json')):
                loop.validate(net,c,name,e)
            if not (out/f'model{e}.pt').exists():
                loop.save(dict(arm=name,lock=lock,epoch=e,net=net.state_dict()),out/f'model{e}.pt')
    if cp.exists():
        state=torch.load(cp,map_location='cpu',weights_only=True)
        assert state['arm']==name and state['lock']==lock
        start=state['epoch']
        assert 1<=start<=int(mode)
        net.load_state_dict(state['net'],strict=True)
        opt.load_state_dict(state['opt'])
        assert int(opt.state[net.log_scale]['step'].item())==start*710
        record(start,state['stats'])
        del state
    else:assert not any(out.iterdir()),'unexpected prior files'
    for e in range(start+1,int(mode)+1):
        torch.manual_seed(95001+e)
        # 'P' selects the historical loss. 'M103' only names the output and locks.
        stats=loop.train_epoch(net,opt,c,'P',e,32)
        assert stats['schedule']==plan['schedules'][e-1]
        loop.save(dict(arm=name,lock=lock,epoch=e,net=net.state_dict(),opt=opt.state_dict(),stats=stats),cp)
        record(e,stats)
    print('finished through',mode,flush=True)
if __name__=='__main__':
    if not __debug__:raise RuntimeError('enable assertions')
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=['check','images','probe','2','6','10'])
    p.add_argument('--images',type=Path,default=D/'images')
    args=p.parse_args()
    run(args.mode,args.images.resolve())
