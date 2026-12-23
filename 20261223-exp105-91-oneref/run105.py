"""Unmodified 91 training. Swap only the freshly built BEiT-3 state before the first optimizer."""
import sys,os,hashlib,json,shutil,time,fcntl,gc
from pathlib import Path
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D/'app'))
import torch
import start91
import core91 as r
from runtime_state78 import atomic_json,file_sha,json_sha,tensor_sha,input_digest
from backup91 import stage,MILESTONES
from ops87 import optimizer,seed_all,loss_on
from auxiliary_interface78 import stream_seed
def read(p):return json.loads(p.read_bytes())
def digest(state):
    h=hashlib.sha256()
    for k,v in sorted(state.items()):
        h.update(str((k,list(v.shape),str(v.dtype))).encode())
        h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()
def install(ctx):
    p=D.parent/'exp103/init448.pt'
    assert file_sha(p)=='7eaaa0076fd4e7993c8acfe479d283a4b18bdb1b9ca35468ecc2ee410252be64'
    w=torch.load(p,map_location='cpu',weights_only=True)['backbone']
    pos='beit3.encoder.embed_positions.A.weight'
    w[pos]=torch.load(D/'pos105.pt',map_location='cpu',weights_only=True)
    assert w[pos].shape==(579,768)
    info=read(D/'export102.json')
    assert info['sha256']=='b67def615ea60871940a9ee901237f1e4e2bb4fd9ab44eb87b54a46ba64dcc27'
    expected='df474d130b556ef96d3e8ea1b5ef881442a49ce5c934ecd496adcb80b71ccf7e'
    assert digest(w)==info['backbone_sha256']==expected
    net=ctx.runtime['model']
    old=net.state_dict()
    assert len(w)==491 and set(w)=={k for k in old if k.startswith('beit3.')}
    other=lambda:{k:tensor_sha(v) for k,v in net.state_dict().items() if not k.startswith('beit3.')}
    before=other()
    assert before and any(k.startswith('auxiliary78.') for k in before)
    for k,v in w.items():
        assert v.dtype==old[k].dtype==torch.float32 and v.shape==old[k].shape
        assert torch.isfinite(v).all() and not torch.equal(v,old[k]),k
    net.beit3.load_state_dict({k[6:]:v for k,v in w.items()},strict=True)
    assert digest({k:v for k,v in net.state_dict().items() if k.startswith('beit3.')})==expected
    assert before==other()
    ctx.runtime['initial_backbone_sha']=json_sha({k:tensor_sha(v) for k,v in net.beit3.state_dict().items()})
    print('NATIVE384_OK',len(w),expected,'other tensors unchanged',len(before),flush=True)
    return dict(backbone=expected,other=before,source=info['sha256'],native=ctx.runtime['initial_backbone_sha'])
def prepare():
    torch.set_num_threads(4)
    assert torch.__version__.split('+')[0]=='2.0.0'
    assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    assert file_sha(D/'checks105.json')=='c944d2637b7c739d1c8ff669eb9ca72b7c9777e8e31da9033aef8a0f1d778cad'
    for name,h in read(D/'checks105.json').items():assert file_sha(D/name)==h,name
    for f in ['audit','images','deps']:assert (D/(f+'.exit')).read_text().strip()=='0'
    ctx=start91.context('S','check',D/'assets',D/'images',D/'verified')
    ctx.out=D/'baseline_metadata'
    start91.guard(ctx)
    stamp=(ctx.checked/'indices.json').stat().st_mtime
    assert time.time()-stamp<1800
    files=list(ctx.images.glob('*.jpg'))
    assert len(files)==30956 and max(p.stat().st_ctime for p in files)<=stamp
    r.preflight(ctx)
    original=read(D/'identity91.json')
    meta=read(ctx.out/'identity.json')
    assert r.resume_identity(meta,original)=='bd0a6f64d523c38ca861f1a279dd4ecb1029a93ce2809953ffcd4f2aad58ac42'
    assert {k for k in original if original[k]!=meta[k]}<={'source'}
    assert set(meta)==set(original)
    print('MATCH_91',ctx.arm,meta['batches'],meta['train_indices'],meta['seed'],flush=True)
    return ctx,meta
def first(ctx):
    net=ctx.runtime['model']
    net.cuda()
    opt=optimizer(ctx.runtime,'warm',1e-5)
    net.train()
    seed_all(stream_seed(ctx.seed,'train',0))
    b=next(iter(r.loader(ctx,'train',0,64)))
    key=input_digest(*b[:4])
    v=loss_on(ctx.runtime,b,1)
    assert torch.isfinite(v) and not opt.state
    return key,float(v.detach())
def main():
    assert sys.argv[1:] in (['baseline'],['check'],['train'])
    mode=sys.argv[1]
    ctx,meta=prepare()
    net=ctx.runtime['model']
    if mode=='baseline':
        noncore={k:tensor_sha(v) for k,v in net.state_dict().items() if not k.startswith('beit3.')}
        key,v=first(ctx)
        print('BASELINE_91',key,v,flush=True)
        assert abs(v-1.7337000370025635)<1e-5
        atomic_json(D/'baseline105.json',dict(key=key,loss=v,other=noncore,id=ctx.id))
        return
    base=read(D/'baseline105.json')
    assert base['id']==ctx.id and abs(base['loss']-1.7337000370025635)<1e-5
    evidence=install(ctx)
    assert base['other']==evidence['other']
    gc.collect()
    meta.update(experiment=105,init=evidence['backbone'],initialization=evidence,
                driver=file_sha(Path(__file__)),launch=file_sha(D/'launch.sh'))
    ctx.id=json_sha(meta)
    ctx.out=out=D/'full105_S'
    if mode=='check':
        key,v=first(ctx)
        assert key==base['key']
        print('MATCH_INPUT',key,'105 loss',v,flush=True)
        atomic_json(D/'checked105.json',dict(id=ctx.id,key=key,loss=v))
        return
    proof=read(D/'checked105.json')
    assert proof['id']==ctx.id and proof['key']==base['key']
    out.mkdir(exist_ok=True)
    if (out/'identity.json').exists():assert read(out/'identity.json')==meta
    else:
        assert not any(out.iterdir())
        atomic_json(out/'identity.json',meta)
    assert not (out/'test.json').exists()
    print('READY',ctx.id,ctx.arm,len(ctx.plan['train']),flush=True)
    net.cuda()
    def backup(label,h):
        if label not in MILESTONES:return
        best=r.select(h,h[-1]['stage'])
        name=best['stage']+'_'+str(best['epoch'])+'.pt'
        assert file_sha(out/name)==best['sha256']
        folder=stage(out,label,name)
        if not (folder/name).exists():os.link(out/name,folder/name)
        assert file_sha(folder/name)==best['sha256']
        atomic_json(folder/'local.json',{p.name:file_sha(p) for p in folder.iterdir() if p.suffix=='.pt'})
    ctx.backup=backup
    if not (out/'probe.json').exists():r.probe(ctx)
    info=read(out/'probe.json')
    assert info['id']==ctx.id and info['gpu']==torch.cuda.get_device_name()
    print('PROBE_OK',info,flush=True)
    if (out/'latest.pt').exists():
        saved=r.load(out/'latest.pt')
        assert saved['id']==ctx.id
        h=saved['history']
        atomic_json(out/'history.json',h)
        backup(h[-1]['stage']+str(h[-1]['epoch']),h)
        del saved
    if not (out/'lock.json').exists():r.backbone(ctx)
    print('BACKBONE_DONE',flush=True)
    h=read(out/'history.json')
    assert [(z['stage'],z['epoch']) for z in h]==[(s,i+1) for s,n in [('warm',10),('full',20)] for i in range(n)]
    for x,y in zip(h,read(D/'reference91.json')):
        assert all(x[k]==y[k] for k in ('stage','epoch','updates','lr'))
    if not (out/'heads_lock.json').exists():r.heads(ctx)
    if not (out/'val.json').exists():r.report(ctx,False)
    assert set(read(out/'val.json'))==set(r.VAL)
    print('DONE 105',ctx.id,flush=True)
if __name__=='__main__':
    if not __debug__:raise RuntimeError()
    with (D/'run105.lock').open('w') as fd:
        fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main()
