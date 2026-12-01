"""CPU-only actual data-pipeline audit; no model creation or GPU operations."""
import importlib.util
import io
import json
import sys
import zipfile
from pathlib import Path

import torch
import torch.nn.functional as F

root=Path('/hy-tmp/layerwise-20261127')
torch.set_num_threads(4)
sys.path.insert(0,str(root/'code'))
spec=importlib.util.spec_from_file_location('audit_eval',root/'code/eval.py')
ev=importlib.util.module_from_spec(spec);spec.loader.exec_module(ev)
args=ev.get_args_parser().parse_args(['--task','grounding'])
for k,v in json.loads((root/'probe_config.json').read_text()).items():
    if hasattr(args,k):setattr(args,k,v)
from datasets import build_dataset,make_transforms
from utils.misc import collate_fn
manifest=json.loads((root/'teacher_train18/manifest.json').read_text())[:512]
with zipfile.ZipFile(root/'splits.zip') as z:
    rows=torch.load(io.BytesIO(z.read('ref_data_shuffled/single_dataset/unc+/unc+_train.pth')))
ds=build_dataset('train',args);ds.transform=make_transforms(args,'val')
ds.images=[rows[m['source_index']] for m in manifest]
targets=[];hard=[];valid=[]
for batch in torch.utils.data.DataLoader(ds,batch_size=16,num_workers=2,shuffle=False,collate_fn=collate_fn):
    images,text,gt,mask=batch[:4]
    targets.append(gt)
    hard.append((F.interpolate(mask.float(),(24,24),mode='nearest')[:,0]>.5).float())
    valid.append(F.adaptive_avg_pool2d((~images.mask.bool()).float()[:,None],(24,24))[:,0])
gt=torch.cat(targets);native=torch.cat(hard);valid=torch.cat(valid)
teacher=torch.load(root/'teacher_train18/predictions.pt',map_location='cpu')
assert torch.equal(gt,teacher['target'][:512])
left=gt[:,:2]-gt[:,2:]/2;right=gt[:,:2]+gt[:,2:]/2
axis=torch.arange(24).float()/24
ox=(torch.minimum(right[:,0,None],axis[None]+1/24)-torch.maximum(left[:,0,None],axis[None])).clamp_min(0)*24
oy=(torch.minimum(right[:,1,None],axis[None]+1/24)-torch.maximum(left[:,1,None],axis[None])).clamp_min(0)*24
fractional=oy[:,:,None]*ox[:,None,:]
center=axis+1/48
centerhard=((center[None,None,:]>=left[:,0,None,None])&(center[None,None,:]<=right[:,0,None,None])&
            (center[None,:,None]>=left[:,1,None,None])&(center[None,:,None]<=right[:,1,None,None])).float()
yy,xx=torch.meshgrid(center,center,indexing='ij')
def centroid(t):
    mass=t.sum((1,2)).clamp_min(1e-8)
    return torch.stack(((t*xx).sum((1,2))/mass,(t*yy).sum((1,2))/mass),-1)
result=dict(samples=512,gt_replay_exact=True,mask_is_instance_segmentation=bool(getattr(args,'enable_seg_mask',False)),
    native_vs_center_disagreement_pct=float((native!=centerhard).float().mean()*100),
    samples_native_vs_center_differ=int((native!=centerhard).flatten(1).any(-1).sum()),
    native_centroid_mean_bias_pixels=((centroid(native)-gt[:,:2]).mean(0)*384).tolist(),
    native_centroid_mae_pixels=float((centroid(native)-gt[:,:2]).abs().mean()*384),
    center_centroid_mae_pixels=float((centroid(centerhard)-gt[:,:2]).abs().mean()*384),
    fractional_centroid_mae_pixels=float((centroid(fractional)-gt[:,:2]).abs().mean()*384),
    native_area_mae=float((native.mean((1,2))-gt[:,2:].prod(-1)).abs().mean()),
    fractional_area_max_error=float((fractional.mean((1,2))-gt[:,2:].prod(-1)).abs().max()),
    scope='Training512 geometric label alignment only; not measured grounding improvement or causal failure diagnosis')
out=root/'patch_target_audit25';out.mkdir(exist_ok=False)
torch.save(dict(target=gt,native=native,center=centerhard,fractional=fractional,valid=valid),out/'targets.pt')
(out/'results.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
