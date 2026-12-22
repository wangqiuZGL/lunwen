"""Linux. Explicit GPU mode, one arm. Official evaluation is separate."""
import argparse,sys,json,os,subprocess,shutil,time
from pathlib import Path
from types import SimpleNamespace
import torch
import core90 as r
from backup90 import stage
from data87 import require
from runtime_state78 import file_sha,atomic_json,json_sha
P=Path(__file__).resolve().parent
ROOT=P.parent
def read(p):return json.loads(p.read_text())
def context(arm,phase,assets,images,checked):
    return SimpleNamespace(out=ROOT/('full90_'+arm),arm=arm,seed=87001,supervision='box',
        annotations=P/'inputs/instances_nogoogle.json',images=images,source=assets/'OneRef-master',
        init=assets/'beit3_base_indomain_patch16_224.pth',spm=assets/'beit3.spm',data='mixed',
        workers=4,infer_batch=32,percent=100,phase=phase,checked=checked)
def guard(ctx):
    require(ctx.arm in ('N','S') and ctx.percent==100,'bad arm or percent')
    require(file_sha(ctx.init)==r.INIT,'only pinned generic BEiT-3 allowed')
    require(r.batches('warm')==(64,512) and r.batches('full')==(16,32),'batch changed')
    require(shutil.disk_usage(ROOT).free>10*2**30 and shutil.disk_usage('/hy-tmp').free>9*2**30,'disk')
def main():
    raise RuntimeError("Archive only: configure a local backup policy before running")
    import fcntl
    p=argparse.ArgumentParser()
    p.add_argument('phase',choices=['check','train','release'])
    p.add_argument('--arm',choices=['S','N'],default='S')
    p.add_argument('--execute',action='store_true')
    p.add_argument('--release-id')
    p.add_argument('--assets',type=Path,default=Path('/root/exp87/assets'))
    p.add_argument('--images',type=Path,default=Path('/root/exp87/images'))
    p.add_argument('--checked',type=Path)
    a=p.parse_args()
    require(a.phase=='check' or a.execute,'explicit GPU execution required')
    require(a.phase!='release' or (a.release_id and not a.checked),'release requires fresh audit + id')
    lock=(ROOT/'run.lock').open('w')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    torch.set_num_threads(4)
    ctx=context(a.arm,a.phase,a.assets,a.images,a.checked)
    out=ctx.out
    guard(ctx)
    if a.checked:
        require(a.images==Path('/root/exp87/images') and a.checked.resolve()==ROOT/'verified','wrong audit path')
        require((ROOT/'check.exit').read_text().strip()=='0','unfinished audit')
        stamp=(a.checked/'indices.json').stat().st_mtime
        require(time.time()-stamp<1800 and len(list(ctx.images.glob('*.jpg')))==30956
            and max(f.stat().st_ctime for f in ctx.images.glob('*.jpg'))<=stamp,'expired audit')
    if a.phase!='check':require(torch.cuda.is_available() and torch.cuda.is_bf16_supported(),'BF16 GPU required')
    ctx.phase='check'
    r.preflight(ctx)
    print('READY',ctx.id,ctx.arm,len(ctx.plan['train']),flush=True)
    if a.phase=='check':return
    ctx.runtime['model'].cuda()
    remote='oss://ARCHIVE_DISABLED/'+ctx.arm+'_'+ctx.id[:16]
    print('OSS',remote,flush=True)
    workers=[]
    recorddir=out.parent/(out.name+'_backup')
    def send(folder):
        if (folder/'verified.json').exists():return
        with (folder/'upload.log').open('ab') as log:
            workers.append(subprocess.Popen([sys.executable,'-u',str(P/'backup90.py'),str(folder),remote],
                stdout=log,stderr=subprocess.STDOUT,start_new_session=True))
    def backup(label,h):
        best=r.select(h,h[-1]['stage'])
        name=best['stage']+'_'+str(best['epoch'])+'.pt'
        require(file_sha(out/name)==best['sha256'],'bad snapshot')
        send(stage(out,label,name))
    ctx.backup=backup
    for folder in sorted(recorddir.glob('*')):
        if folder.is_dir():send(folder)
    if a.phase=='train':
        require(not (out/'test.json').exists(),'released')
        if not (out/'probe.json').exists():r.probe(ctx)
        info=read(out/'probe.json')
        require(info['id']==ctx.id and info['gpu']==torch.cuda.get_device_name(),'probe mismatch')
        print('PROBE_OK',info,flush=True)
        if (out/'latest.pt').exists():
            state=r.load(out/'latest.pt')
            require(state['id']==ctx.id,'resume mismatch')
            h=state['history']
            atomic_json(out/'history.json',h)
            label=h[-1]['stage']+str(h[-1]['epoch'])
            if not (recorddir/label).exists():backup(label,h)
            del state
        if not (out/'lock.json').exists():r.backbone(ctx)
        print('BACKBONE_DONE',flush=True)
        if not (out/'heads_lock.json').exists():r.heads(ctx)
        if not (out/'val.json').exists():r.report(ctx,False)
        if not (recorddir/'final').exists():backup('final',read(out/'history.json'))
        labels=['warm1','warm2']+['full'+str(i) for i in range(1,9)]+['final']
    else:
        require(ctx.id==a.release_id and (out/'val.json').exists() and
                (recorddir/'final/verified.json').exists() and not (out/'test.json').exists(),'release denied')
        r.report(ctx,True)
        backup('release',read(out/'history.json'))
        labels=['release']
    for job in workers:job.wait()
    missing=[x for x in labels if not (recorddir/x/'verified.json').exists()]
    require(not missing,'backup incomplete '+str(missing))
    print('VERIFIED_DONE',labels,flush=True)
if __name__=='__main__':main()
