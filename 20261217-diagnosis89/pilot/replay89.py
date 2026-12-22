from pathlib import Path
import sys,os,json,subprocess,fcntl
base=Path(__file__).resolve().parent
sys.path.insert(0,str(base/'pilot'))
import pilot89 as v
r=v.r
from types import SimpleNamespace
root=v.ROOT
out=base/'replay'
guard=open(base/'replay.lock','w')
fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
v.torch.set_num_threads(4)
assert v.torch.cuda.is_bf16_supported() and v.torch.cuda.get_device_name(0)==v.read(base/'pilot/probe.json')['gpu']
ctx=SimpleNamespace(out=out,arm='S',supervision='box',data='mixed',percent=20,seed=87001,images=root/'images',workers=4,infer_batch=32,phase='backbone',annotations=v.P/'inputs/instances_nogoogle.json',source=root/'assets/OneRef-master',init=root/'assets/beit3_base_indomain_patch16_224.pth',spm=root/'assets/beit3.spm')
print('preflight',flush=True)
r.preflight(ctx)
assert ctx.id==v.AID and len(ctx.plan['train'])==22933
meta=v.read(out/'identity.json')
meta.update(experiment='89_replay_20261217',batch_warm=[64,512],batch_full=[16,32],runner=v.file_sha(__file__))
ctx.id=v.json_sha(meta)
if (out/'protocol89.json').exists(): assert v.json_sha(v.read(out/'protocol89.json'))==ctx.id
v.atomic_json(out/'protocol89.json',meta)
r.batches=lambda stage:(64,512) if stage=='warm' else (16,32)
def commit(p,data):
    v.atomic_json(p,data)
    if p.name=='history.json':
        latest=data[-1]
        label=latest['stage']+str(latest['epoch'])
        if latest['stage']=='full':
            v.atomic_json(out/'comparison.json',v.compare(v.read(base/'pilot/history.json'),[x for x in data if x['stage']=='full']))
        subprocess.run(['bash',str(base/'backup89.sh'),label],check=True)
r.atomic_json=commit
if not (out/'lock.json').exists():
    print('BEGIN',ctx.id,flush=True)
    r.backbone(ctx)
print('BACKBONE_DONE',flush=True)
import pipeline87
original=pipeline87.DataLoader
class Stream(original):
    def __init__(self,*a,**kw):
        kw['pin_memory']=False
        super().__init__(*a,**kw)
    def __iter__(self):
        for image,text,box,mask,wh,j,q in super().__iter__():
            yield image,text,box.clone(),mask,wh.clone(),j.clone(),q.clone()
pipeline87.DataLoader=Stream
if not (out/'heads_lock.json').exists():r.heads(ctx)
if not (out/'val.json').exists():r.report(ctx,False)
subprocess.run(['bash',str(base/'backup89.sh'),'final'],check=True)
print('VALIDATION_DONE',flush=True)
