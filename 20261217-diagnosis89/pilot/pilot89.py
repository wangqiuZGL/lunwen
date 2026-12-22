"""A warm_2 -> full epochs 1,2 only. Run in a separate process."""
from pathlib import Path
from types import SimpleNamespace
import argparse, json, sys, time, shutil, math, subprocess, os
ROOT=Path('/root/exp87')
HERE=Path(__file__).resolve().parent
P=ROOT/'mixed87'
A=ROOT/'runs/mixed20_S_box_87001'
B=ROOT/'runs/mixed20_S_mask_87001'
OUT=HERE/'result'
sys.path.insert(0,str(P))
import torch
import run87 as r
from runtime_state78 import file_sha,json_sha,atomic_json,atomic_checkpoint
from data87 import VAL,require
AID='a422977b608136ac3a4eba05585128a5ec6790619c9681383e9f0c7dc4cb0bd8'
AHIST='283e25d34807e889dfbc5d3a19501dfe98e61c80799c9bc738853fafeef797f9'
INIT='3f5626bf3687cfa9fb64ee328dbffd86160a26de11f7fe62b65ec15c25632f3c'
def read(p):
    return json.loads(p.read_text())
def reference():
    meta=read(A/'identity.json')
    require(json_sha(meta)==AID and file_sha(A/'history.json')==AHIST,'wrong A')
    h=read(A/'history.json')
    warm=r.select(h,'warm')
    require(warm['epoch']==2 and warm['sha256']==INIT,'wrong warm')
    require(read(A/'probe.json')['id']==AID,'missing A memory check')
    return meta,h
def prepare():
    meta,h=reference()
    ctx=SimpleNamespace(out=A,id=AID,arm='S',supervision='box',data='mixed',percent=20,seed=87001,
        images=ROOT/'images',workers=4,infer_batch=32,warm=2,full=8)
    for k in ('data','arm','supervision','percent','seed','workers','infer_batch','warm','full'):
        require(getattr(ctx,k)==meta[k],k)
    require({f.name:file_sha(f) for f in P.glob('*.py')}==meta['source'],'changed code')
    source=ROOT/'assets/OneRef-master'
    pins=read(P/'pins.json')
    require(json_sha(pins)==meta['native'] and {f.relative_to(source).as_posix():file_sha(f) for f in source.rglob('*.py')}==pins['runtime_python_sha256'],'native')
    paths=dict(config=P/'config.json',init=ROOT/'assets/beit3_base_indomain_patch16_224.pth',spm=ROOT/'assets/beit3.spm')
    require(file_sha(paths['config'])==meta['config'] and file_sha(paths['init'])==r.INIT and file_sha(paths['spm'])==pins['files']['spm']['sha256'],'assets')
    ctx.db=r.read(P/'inputs/instances_nogoogle.json')
    ctx.plan,audit=r.audit(ctx.db,ctx.images)
    require(json_sha(audit)==json_sha(meta['audit']),'split or RGB changed')
    idx=r.subset(ctx.db['train'],ctx.plan['train'],20,ctx.seed)
    require(len(idx)==22933 and json_sha(idx)==meta['train_indices'],'samples')
    ctx.plan['train']=idx
    from model87 import build_runtime
    ctx.runtime=build_runtime(paths,source,ctx.seed,ctx.arm)
    require(ctx.runtime['initial_backbone_sha']=='b50f91649166cf70c2d4436e700b71199fe6c3474aec191726bc126cb19bd2e5','base')
    ctx.runtime['model'].load_state_dict(r.locked(ctx,h,'warm')['model'],strict=True)
    ctx.out=OUT
    protocol=dict(experiment=89,script=file_sha(__file__),parent=AID,warm_sha=INIT,reference=AHIST,
        micro=16,accumulation=2,effective_batch=32,epochs=[1,2],cosine_horizon=8,seed=ctx.seed,
        train_indices=meta['train_indices'],workers=ctx.workers,supervision='box',train_rows=len(idx))
    ctx.id=json_sha(protocol)
    return ctx,h,protocol
def gate():
    # B val.json is written atomically after all three evaluations. Its GPU process must also exit.
    while True:
        state=(ROOT/'state').read_text().strip()
        if (B/'val.json').is_file():
            bid=json_sha(read(B/'identity.json'))
            require(read(B/'lock.json')['id']==bid==read(B/'heads_lock.json')['id'],'B provenance')
            val=read(B/'val.json')
            require(set(val)==set(VAL) and all(math.isfinite(val[k]['edge']['acc50']) for k in VAL),'B validation incomplete')
            if 'pilotMask87/val' not in state or 'EXIT' in state:
                used=int(subprocess.check_output(['nvidia-smi','-i','0','--query-gpu=memory.used','--format=csv,noheader,nounits'],text=True).strip())
                if used<500:return
        if 'EXIT' in state and not (B/'val.json').is_file():
            raise RuntimeError('B incomplete: '+state)
        time.sleep(2)
def compare(h,records):
    out=[]
    for z in records:
        old=next(t for t in h if t['stage']=='full' and t['epoch']==z['epoch'])
        row={'epoch':z['epoch'],'metrics':{}}
        for k in VAL:
            a,b=old['val'][k],z['val'][k]
            require(a['n']==b['n'],'validation count changed')
            row['metrics'][k]={m:[a[m],b[m],b[m]-a[m]] for m in ('acc50','acc75','miou')}
        row['macro_acc50']=[old['score'],z['score'],z['score']-old['score']]
        out.append(row)
    return dict(columns=['A','experiment89','delta_pp'],epochs=out)
def run(ctx,h,protocol):
    require(torch.cuda.is_available() and torch.cuda.is_bf16_supported(),'GPU unavailable')
    require(torch.cuda.get_device_name()==read(A/'probe.json')['gpu'],'GPU changed')
    require(shutil.disk_usage(HERE).free>8*2**30,'disk')
    OUT.mkdir(exist_ok=True)
    pid=OUT/'identity.json'
    if pid.exists():require(json_sha(read(pid))==ctx.id,'changed protocol')
    else:
        require(not any(OUT.iterdir()),'nonempty output')
        atomic_json(pid,protocol)
    model=ctx.runtime['model'].cuda()
    opt=r.optimizer(ctx.runtime,'full',1e-5)
    records=[]
    last=OUT/'latest.pt'
    if last.exists():
        saved=r.load(last)
        require(saved['id']==ctx.id,'resume id')
        model.load_state_dict(saved['model'])
        opt.load_state_dict(saved['optimizer'])
        records=saved['history']
        del saved
    require(r.batches('full')==(16,192),'A batch')
    r.batches=lambda stage:(16,32)
    for ep in range(len(records),2):
        start=time.time()
        print('BEGIN',ep+1,flush=True)
        r.train_epoch(ctx,'full',ep,8,opt)
        steps=max(int(x['step']) for x in opt.state.values() if 'step' in x)
        require(steps==717*(ep+1),'optimizer step mismatch')
        print('VALIDATE',ep+1,steps,flush=True)
        val={k:r.evaluate(ctx,k)[0] for k in VAL}
        rec=dict(stage='full',epoch=ep+1,val=val,score=r.macro(val),seconds=time.time()-start,
                 total_updates=steps,lr=[g['lr'] for g in opt.param_groups])
        records.append(rec)
        print('COMPARE',compare(h,records)['epochs'][-1],flush=True)
        atomic_checkpoint(last,dict(id=ctx.id,history=records,optimizer=opt.state_dict(),model=model.state_dict()))
        atomic_json(OUT/'history.json',records)
        atomic_json(OUT/'comparison.json',compare(h,records))
        if ep==0:
            atomic_checkpoint(OUT/'epoch1.pt',dict(id=ctx.id,model=model.state_dict(),epoch=1))
    require([z['epoch'] for z in records]==[1,2],'two epochs only')
    atomic_json(OUT/'history.json',records)
    atomic_json(OUT/'comparison.json',compare(h,records))
    atomic_json(OUT/'done.json',dict(id=ctx.id,epochs=2,updates=1434))
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('mode',choices=['check','after-b'])
    args=parser.parse_args()
    torch.set_num_threads(4)
    context,history,protocol=prepare()
    print('CPU_READY',context.id,flush=True)
    if args.mode=='after-b':
        gate()
        print('B_VALIDATED',time.time(),flush=True)
        run(context,history,protocol)

