import shutil
"""Explicit phases. GPU operations require --execute. No job starts on import."""
import argparse,json,math,time,sys
from pathlib import Path
import torch
from data87 import VAL,TEST,read,audit,subset,require
from pipeline87 import collect,metrics,loader
from ops87 import optimizer,loss_on,seed_all
from runtime_state78 import file_sha,json_sha,atomic_checkpoint,atomic_json
from auxiliary_interface78 import stream_seed
from train84 import prepare,fit,Edge84,clip

HERE=Path(__file__).resolve().parent
INIT='6bd34b5c94c5eb8f887756db0ac6c65e0a8ecc8d55fb08e3099e8f55838c1818'
HEAD_SEEDS=(84001,84002,84003)
def load(p):return torch.load(p,map_location='cpu',weights_only=True)
def macro(scores):
    require(set(scores)==set(VAL),'validation only')
    return sum(scores[k]['acc50'] for k in VAL)/len(VAL)
def select(history,stage):
    return max((h for h in history if h['stage']==stage),key=lambda h:(h['score'],-h['epoch']))
def batches(stage):
    return {'warm':(64,512),'full':(16,32)}[stage]
def train_epoch(ctx,stage,ep,lim,opt):
    model=ctx.runtime['model']
    model.train()
    idx=ep+(ctx.warm if stage=='full' else 0)
    seed_all(stream_seed(ctx.seed,'train',idx))
    lr=(2.5e-4 if stage=='warm' else 3e-5)*.5*(1+math.cos(math.pi*ep/lim))
    for g in opt.param_groups:
        if g['role78']=='base':g['lr']=lr
    micro,total=batches(stage)
    data=loader(ctx,'train',idx,micro)
    opt.zero_grad(set_to_none=True)
    n=len(data.dataset)
    seen=0
    for i,b in enumerate(data):
        size=len(b[2])
        window=min(total,n-(seen//total)*total)
        loss=loss_on(ctx.runtime,b,ep*len(data)+i+1)
        (loss*(size/window)).backward()
        seen+=size
        if seen%total==0 or seen==n:
            opt.step()
            opt.zero_grad(set_to_none=True)
            model.auxiliary78.validate_scalars()
        if i%64==0:print(stage,ep+1,seen,n,float(loss),flush=True)
    require(seen==n,'incomplete epoch')

def evaluate(ctx,key,features=False):
    d=collect(ctx,key,features)
    return metrics(d['pred'],d['target']),d

def probe(ctx):
    # Separate GPU process only. Forward/backward memory check, no optimizer step or weights saved.
    require(not (ctx.out/'latest.pt').exists(),'run probe before training only')
    peaks={}
    for stage in ('warm','full'):
        opt=optimizer(ctx.runtime,stage,1e-5)
        ctx.runtime['model'].train()
        micro,_=batches(stage)
        src=iter(loader(ctx,'train',0,micro))
        torch.cuda.reset_peak_memory_stats()
        for j in range(2):
            loss=loss_on(ctx.runtime,next(src),j+1)
            loss.backward()
        torch.cuda.synchronize()
        params=[p for g in opt.param_groups for p in g['params']]
        require(all(p.grad is None or torch.isfinite(p.grad).all() for p in params),'invalid gradients')
        peak=torch.cuda.max_memory_allocated()
        extra=sum(2*p.numel()*p.element_size() for p in params)
        cap=torch.cuda.get_device_properties(0).total_memory
        require(peak+extra<.93*cap,'insufficient estimated AdamW headroom')
        peaks[stage]=dict(peak_bytes=peak,estimated_state_bytes=extra)
        opt.zero_grad(set_to_none=True)
        del src,loss,opt,params
    atomic_json(ctx.out/'probe.json',dict(id=ctx.id,gpu=torch.cuda.get_device_name(0),peaks=peaks))

def backbone(ctx):
    model=ctx.runtime['model']
    root=ctx.out
    last=root/'latest.pt'
    saved=load(last) if last.exists() else None
    if saved:require(saved['id']==ctx.id,'resume mismatch')
    history=saved['history'] if saved else []
    require(not (root/'lock.json').exists(),'completed backbone locked')
    for stage,lim in [('warm',ctx.warm),('full',ctx.full)]:
        done=sum(h['stage']==stage for h in history)
        if done==lim:continue
        if not done and stage=='full':
            model.load_state_dict(locked(ctx,history,'warm')['model'])
        opt=optimizer(ctx.runtime,stage,1e-5)
        if done:
            require(saved['stage']==stage,'stage mismatch')
            model.load_state_dict(saved['model'])
            opt.load_state_dict(saved['optimizer'])
        saved=None
        for ep in range(done,lim):
            require(shutil.disk_usage(root).free>5*2**30,'insufficient checkpoint space')
            print('BEGIN',stage,ep+1,lim,time.strftime('%F %T'),flush=True)
            started=time.time()
            train_epoch(ctx,stage,ep,lim,opt)
            byset={k:evaluate(ctx,k)[0] for k in VAL}
            record=dict(stage=stage,epoch=ep+1,score=macro(byset),val=byset,seconds=time.time()-started)
            updates=max(int(x['step']) for x in opt.state.values() if 'step' in x)
            require(updates==(ep+1)*math.ceil(len(ctx.plan['train'])/batches(stage)[1]),'wrong optimizer updates')
            record.update(updates=updates,lr=[g['lr'] for g in opt.param_groups])
            previous=select(history,stage) if ep else None
            history.append(record)
            if select(history,stage) is record:
                p=root/(stage+'_'+str(ep+1)+'.pt')
                atomic_checkpoint(p,dict(id=ctx.id,model=model.state_dict(),stage=stage,epoch=ep+1))
                record['sha256']=file_sha(p)
            atomic_checkpoint(last,dict(id=ctx.id,model=model.state_dict(),optimizer=opt.state_dict(),history=history,stage=stage))
            atomic_json(root/'history.json',history)
            ctx.backup(stage+str(ep+1),history)
            # Retain one committed best per stage and the latest resume checkpoint.
            if previous and 'sha256' in record:
                obsolete=root/(stage+'_'+str(previous['epoch'])+'.pt')
                if obsolete.is_file() and not obsolete.is_symlink() and file_sha(obsolete)==previous['sha256']:
                    obsolete.unlink()
            print('VALIDATED',time.strftime('%F %T'),record,flush=True)
            if stage=='full' and ep+1<=8:
                reference=json.loads((HERE/'reference90.json').read_text())[ep+1]
                require(reference['stage']=='full' and reference['epoch']==ep+1,'reference mismatch')
                print('COMPARE_90',ep+1,{k:round(byset[k]['acc50']-reference['val'][k]['acc50'],4) for k in VAL},flush=True)
        del opt
    best=select(history,'full')
    locked(ctx,history,'full')
    atomic_json(root/'lock.json',dict(id=ctx.id,best=best))

def locked(ctx,history,stage):
    rec=select(history,stage)
    p=ctx.out/(stage+'_'+str(rec['epoch'])+'.pt')
    require(file_sha(p)==rec['sha256'],'selected weight changed')
    ck=load(p)
    require(ck['id']==ctx.id and ck['epoch']==rec['epoch'] and ck['stage']==stage,'wrong selection')
    return ck

def restore(ctx):
    lock=json.loads((ctx.out/'lock.json').read_text())
    require(lock['id']==ctx.id,'lock mismatch')
    ctx.runtime['model'].load_state_dict(locked(ctx,[lock['best']],'full')['model'])
    ctx.runtime['model'].requires_grad_(False).eval()
    return lock['best']['sha256']

def heads(ctx):
    base=restore(ctx)
    out=ctx.out/'heads.pt'
    require(not out.exists(),'heads already fixed')
    _,d=evaluate(ctx,'train',True)
    require(set(d['row'].tolist())==set(ctx.plan['train']),'unexpected cache indices')
    states={}
    for mode in ('geometry','edge'):
        inputs=prepare(d,mode,'cuda')
        for seed in HEAD_SEEDS:
            seed_all(seed)
            net=Edge84().cuda()
            losses=fit(net,inputs,seed,epochs=10)
            states[mode+str(seed)]=dict(state=net.cpu().state_dict(),loss=losses)
        del inputs
    atomic_checkpoint(out,dict(id=ctx.id,base=base,states=states))
    atomic_json(ctx.out/'heads_lock.json',dict(id=ctx.id,sha=file_sha(out)))

@torch.no_grad()
def report(ctx,testing):
    base=restore(ctx)
    out=ctx.out/'heads.pt'
    lock=json.loads((ctx.out/'heads_lock.json').read_text())
    require(lock==dict(id=ctx.id,sha=file_sha(out)),'head changed')
    pack=load(out)
    require(pack['id']==ctx.id and pack['base']==base,'wrong head lineage')
    result={}
    if testing:
        # Official validation scores are reported only after all model selection is frozen.
        for k in VAL:ctx.plan[k]=list(range(len(ctx.db[k])))
    for k in (TEST+VAL) if testing else VAL:
        baseline,d=evaluate(ctx,k,True)
        cropped=clip(d['pred'],d['wh'].double()).float()
        res={'coarse':baseline,'clip_only':metrics(cropped,d['target'])}
        preds={'clip_only':cropped}
        for mode in ('geometry','edge'):
            x,b,t,wh=prepare(d,mode,'cpu')
            for seed in HEAD_SEEDS:
                key=mode+str(seed)
                net=Edge84()
                net.load_state_dict(pack['states'][key]['state'])
                preds[key]=clip(net.eval()(x,b),wh.double()).float()
                res[key]=metrics(preds[key],t)
            res[mode]={metric:sum(res[mode+str(s)][metric] for s in HEAD_SEEDS)/len(HEAD_SEEDS)
                       for metric in ('acc50','acc75','miou')}
        result[k]=res
        atomic_checkpoint(ctx.out/(('official_' if testing else 'select_')+k+'.pt'),dict(id=ctx.id,predictions=preds,cache=d))
    atomic_json(ctx.out/('test.json' if testing else 'val.json'),result)

def resume_identity(meta,previous):
    if json_sha(previous)==json_sha(meta):return json_sha(meta)
    # Legacy S checkouts: only the reviewed backup-policy migration is allowed.
    require(json_sha(previous)=='bd0a6f64d523c38ca861f1a279dd4ecb1029a93ce2809953ffcd4f2aad58ac42','unknown legacy run')
    require(set(meta['source'])==set(previous['source']),'source inventory changed')
    src=dict(meta['source'])
    for name in ('start91.py','backup91.py','core91.py'):src[name]=previous['source'][name]
    require(json_sha(dict(meta,source=src))==json_sha(previous),'training settings changed')
    return json_sha(previous)

def preflight(ctx):
    from model87 import build_runtime
    pins=json.loads((HERE/'pins.json').read_text())
    require({p.relative_to(ctx.source).as_posix():file_sha(p) for p in ctx.source.rglob('*.py')}==pins['runtime_python_sha256'],'native runtime changed')
    require(file_sha(ctx.init)==INIT and file_sha(ctx.spm)==pins['files']['spm']['sha256'],'wrong initialization/tokenizer')
    ctx.db=read(ctx.annotations)
    if ctx.checked:
        ctx.plan=json.loads((ctx.checked/'indices.json').read_text())
        checks=json.loads((ctx.checked/'audit.json').read_text())
        require(file_sha(ctx.checked/'indices.json')==checks['plan_sha'],'plan contents changed')
        require(checks['pixel_check'] and checks['source']==file_sha(ctx.annotations),'unverified input')
    else:
        ctx.plan,checks=audit(ctx.db,ctx.images)
    require(checks['images_sha']=='1ca0c792d50b8ef12c054de197f4c8a9c5eca7774370a33951849e55170266ab',
            'RGB set differs from reviewed experiment 87; re-audit before continuing')
    require(checks['plan_sha']=='6cd53ca3471033f7ebc0ba603674124217d621b35dd7e8878a9987ddff83ba19',
            'split differs from pixel-isolated plan')
    ctx.plan['train']=subset(ctx.db['train'],ctx.plan['train'],100,ctx.seed)
    require(ctx.percent==100 and ctx.data=='mixed' and ctx.supervision=='box','fixed full-data protocol')
    require(len(ctx.plan['train'])==113701 and checks['filtered']['train']['images']==24407,'full data count')
    ctx.warm,ctx.full=10,20
    meta=dict(experiment=91,init=INIT,batches=[batches('warm'),batches('full')],data=ctx.data,source={p.name:file_sha(p) for p in HERE.glob('*.py')},config=file_sha(HERE/'config.json'),arm=ctx.arm,
              native=json_sha(pins),supervision=ctx.supervision,seed=ctx.seed,percent=ctx.percent,workers=ctx.workers,
              infer_batch=ctx.infer_batch,train_rows=len(ctx.plan['train']),audit=checks,
              warm=ctx.warm,full=ctx.full,edge_epochs=10,heads=HEAD_SEEDS,train_indices=json_sha(ctx.plan['train']))
    ctx.id=json_sha(meta)
    ctx.out.mkdir(parents=True,exist_ok=True)
    path=ctx.out/'identity.json'
    if path.exists():
        ctx.id=resume_identity(meta,json.loads(path.read_text()))
        if ctx.id!=json_sha(meta):atomic_json(ctx.out/'storage_policy_revision.json',meta)
    else:
        require(ctx.phase in ('probe','backbone','check') and not any(ctx.out.iterdir()),'need fresh backbone directory')
        atomic_json(path,meta)
    paths=dict(config=HERE/'config.json',init=ctx.init,spm=ctx.spm)
    ctx.runtime=build_runtime(paths,ctx.source,ctx.seed,ctx.arm)
    require(ctx.runtime['initial_backbone_sha']=='b50f91649166cf70c2d4436e700b71199fe6c3474aec191726bc126cb19bd2e5','unexpected backbone')
    if ctx.phase!='check':ctx.runtime['model'].cuda()


