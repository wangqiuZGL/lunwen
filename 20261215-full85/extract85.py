"""Frozen full S inference. Single unmodified view, never fit on evaluation splits."""
import torch,json,time,sys,os,hashlib
from pathlib import Path
from types import SimpleNamespace
from readout82 import iou
from torch.utils.data import DataLoader
def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for block in iter(lambda:f.read(4194304),b''):h.update(block)
    return h.hexdigest()
root=Path('../exp82').resolve()
runtime=root/'runtime/OneRef-master'
pins=json.loads(Path('pins.json').read_text())
assert {p.relative_to(runtime).as_posix():sha(p) for p in runtime.rglob('*.py')}==pins['runtime_python_sha256']
assert sha(root/'tools/auxiliary_interface78.py')==pins['code']['auxiliary_interface78.py']
paths={k:root/'inputs'/v['path'] for k,v in json.loads((root/'inputs/input_spec.json').read_text())['files'].items()}
for k in ['config','spm','clip_bpe','train_annotations','val_annotations','testA_annotations','testB_annotations','eval_image_manifest']:
    assert sha(paths[k])==pins['files'][k]['sha256']
sys.path[:0]=[str(runtime),str(root/'tools')]
from auxiliary_interface78 import AuxiliaryInterface78
from datasets import build_dataset,make_transforms
from timm.models import create_model
import models.OneRef_model
from utils.misc import collate_fn
torch.set_num_threads(2)
cfg=json.loads(paths['config'].read_text())
cfg.update(sentencepiece_model=str(paths['spm']),data_root=str(root/'assets/image_data'),split_root=str(root/'assets/splits'),frozen_backbone=False,enable_ref_mim=False,enable_ref_mlm=False,distributed=False,world_size=1)
opt=SimpleNamespace(**cfg)
ck=Path('best_full.pth')
assert sha(ck)=='7c67b75748666b46bcdad7cd7cd59734ff155efc2ff2c03c29a7002a1a784779'
model=create_model(opt.model+'_grounding',sys_args=opt,pretrained=False,drop_path_rate=opt.drop_path,vocab_size=opt.vocab_size,checkpoint_activations=opt.checkpoint_activations)
model.auxiliary78=AuxiliaryInterface78('S')
model.load_state_dict(torch.load(ck,map_location='cpu',weights_only=False)['model'],strict=True)
model.eval().requires_grad_(False).cuda()
buf={}
orig=model.auxiliary78.pool_weights
def capture(scores):
    buf['s']=scores.detach()
    return orig(scores)
model.auxiliary78.pool_weights=capture
@torch.no_grad()
def forward(image,text):
    return model(image.tensors,image.mask,text)[0]
def bench(ds):
    measurements={}
    raw=[ds[i] for i in range(32)]
    for n in (32,96,160,208):
        try:
            image,text=collate_fn((raw*7)[:n])[:2]
            image=image.to('cuda')
            torch.cuda.reset_peak_memory_stats()
            forward(image,text);torch.cuda.synchronize()
            start=time.perf_counter()
            for _ in range(3):forward(image,text)
            torch.cuda.synchronize()
            peak=torch.cuda.max_memory_allocated()/2**30
            speed=3*n/(time.perf_counter()-start)
            print('bench',n,round(peak,2),round(speed,2))
            if peak<21.5:measurements[n]=speed
            if peak>17:break
        except torch.cuda.OutOfMemoryError:
            print('stop benchmark at',n);break
    torch.cuda.empty_cache()
    Path('bench.json').write_text(json.dumps(measurements))
def run(split):
    ds=build_dataset(split,opt)
    train=split=='train'
    ds.transform=make_transforms(opt,'val')
    if train:
        assert sha('full_train_manifest.json')=='97029b09e631bc48b4fd4121f2ecab5c6e78db8f4fa0f472e0a0c18cd9ac6c8f'
        rows=json.loads(Path('full_train_manifest.json').read_text())
        assert len(rows)==len(ds)==120191 and all(r['source_index']==i for i,r in enumerate(rows))
        assert Path('images.ok').exists()
        batch=int(sys.argv[2])
    else:
        ref=Path('selected_'+split)
        r=json.loads((ref/'results.json').read_text())
        assert sha(ref/'predictions.pt')==r['predictions_sha256'] and sha(ref/'manifest.json')==r['manifest_sha256']
        rows=json.loads((ref/'manifest.json').read_text())
        assert len(rows)==len(ds)
        hist=torch.load(ref/'predictions.pt',weights_only=True,map_location='cpu')
        batch=32
        imgs=json.loads(paths['eval_image_manifest'].read_text())
        for name in {x['image'] for x in rows}:assert sha(Path(opt.data_root)/'other/images/mscoco/images/train2014'/name)==imgs[name]
    assert all(r['image']==z[0] and r['phrase']==z[3] for r,z in zip(rows,ds.images))
    if split=='val':bench(ds)
    wh=torch.tensor([[r[1]['width'],r[1]['height']] for r in ds.images])
    loader=DataLoader(ds,batch_size=batch,shuffle=False,num_workers=8,prefetch_factor=2,collate_fn=collate_fn)
    pred=[];target=[];maps=[];seen=0;start=time.time()
    for step,b in enumerate(loader):
        image,text,t=b[:3]
        p=forward(image.to('cuda'),text).cpu()
        if not train:
            sl=slice(seen,seen+len(t))
            assert torch.equal(hist['target'][sl],t)
            assert (p-hist['pred'][sl]).abs().max()<2e-4
        pred.append(p);target.append(t);maps.append(buf['s'].cpu())
        seen+=len(t)
        if step%40==0:print(split,seen,round(time.time()-start,1),round(seen/(time.time()-start),1))
    p,t,m=map(torch.cat,(pred,target,maps))
    assert m.shape==(len(rows),576) and torch.isfinite(m).all() and torch.isfinite(p).all()
    if not train:
        assert torch.equal(iou(p,t)>=.5,hist['iou'].flatten()>=.5)
        print(split,'max error',float((p-hist['pred']).abs().max()))
    torch.save(dict(pred=p,target=t,wh=wh,scores=m,scale=model.auxiliary78.positive_scale().item(),bias=model.auxiliary78.bias.item()),split+'.tmp')
    os.replace(split+'.tmp',split+'.pt')
    print('done',split,seen,int((iou(p,t)>=.5).sum()),time.time()-start)
for split in sys.argv[1].split(','):run(split)

