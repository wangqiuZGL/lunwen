"""One frozen backbone forward, native replay and fixed candidate coverage pilot."""
import argparse,importlib.util,io,json,sys,time,zipfile
from pathlib import Path
import torch
import torch.nn.functional as F
from spatial_candidates36 import readout,self_check
from run_spatial_readout_probe import iou_giou,corners


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',default='/hy-tmp/layerwise-20261127');p.add_argument('--output',required=True)
    p.add_argument('--manifest',required=True);p.add_argument('--reference',required=True);p.add_argument('--seconds',type=int,default=600)
    a=p.parse_args();root=Path(a.root);out=root/a.output;out.mkdir(exist_ok=False);start=time.monotonic();self_check()
    torch.set_num_threads(4);sys.path.insert(0,str(root/'code'))
    spec=importlib.util.spec_from_file_location('spatial_eval',root/'code/eval.py');ev=importlib.util.module_from_spec(spec);spec.loader.exec_module(ev)
    args=ev.get_args_parser().parse_args(['--task','grounding'])
    for k,v in json.loads((root/'probe_config.json').read_text()).items():
        if hasattr(args,k):setattr(args,k,v)
    args.eval_model=str(root/'baseline_model_only.pth');args.output_dir=str(out);args.eval_set='val';args.batch_size=16;args.num_workers=2
    args.distributed=False;args.world_size=1;args.enable_syntax_bias=False;args.enable_ptp_aux=False
    manifest=json.loads(Path(a.manifest).read_text());(out/'manifest.json').write_text(json.dumps(manifest))
    def run(args,model,unused,device):
        from datasets import build_dataset,make_transforms
        from utils.misc import collate_fn
        from torch.utils.data import DataLoader
        model.load_state_dict(torch.load(args.eval_model,map_location='cpu')['model'],strict=True)
        adapt=torch.load(root/'long_native21_seed42/final_model.pt',map_location='cpu')
        expected={k for k in model.state_dict() if k.startswith(('beit3.','vision_head.','language_head.','visu_proj.','bbox_embed.'))}
        assert adapt['epoch']==30 and set(adapt['state'])==expected
        model.load_state_dict(adapt['state'],strict=False);model.eval().requires_grad_(False)
        ds=build_dataset('train',args);ds.transform=make_transforms(args,'val')
        with zipfile.ZipFile(root/'splits.zip') as z:rows=torch.load(io.BytesIO(z.read('ref_data_shuffled/single_dataset/unc+/unc+_train.pth')))
        ds.images=[rows[m['source_index']] for m in manifest]
        assert all(str(r[0])==m['image'] and str(r[3])==m['phrase'] for r,m in zip(ds.images,manifest))
        ref=torch.load(a.reference,map_location='cpu');refmanifest=json.loads((Path(a.reference).parent/'manifest.json').read_text())
        lookup={m['source_index']:i for i,m in enumerate(refmanifest)};ids=[lookup[m['source_index']] for m in manifest]
        expected_pred=ref['pred']['original'][ids]
        image_dir=root/'assets/image_data/other/images/mscoco/images/train2014'
        missing={m['image'] for m in manifest if not (image_dir/m['image']).exists()}
        if missing:
            with zipfile.ZipFile(root/'images.zip') as z:
                members={Path(n).name:n for n in z.namelist() if n.endswith('.jpg')}
                for name in missing:(image_dir/name).write_bytes(z.read(members[name]))
        captured={};handles=[]
        for key in ['vision_head','language_head','visu_proj']:
            def capture(m,ins,result,key=key):captured[key]=result.detach()
            handles.append(getattr(model,key).register_forward_hook(capture))
        preds={k:[] for k in ['native','peaks','fixed_windows']};targets=[];centers=[];max_replay=0.;max_archive=0.
        for step,batch in enumerate(DataLoader(ds,batch_size=16,num_workers=2,shuffle=False,collate_fn=collate_fn)):
            if time.monotonic()-start>a.seconds:raise TimeoutError('spatial pilot time budget')
            images,text,gt=batch[:3];images=images.to(device)
            with torch.no_grad():
                native=model(images.tensors,images.mask,text)[0]
                scores=(F.normalize(captured['vision_head'][:,1:],dim=-1)*F.normalize(captured['language_head'][:,0,None],dim=-1)).sum(-1)
                projected=captured['visu_proj'][:,1:]
                replay=model.bbox_embed((scores.softmax(-1)[:,:,None]*projected).sum(1)).sigmoid()
                valid=F.adaptive_avg_pool2d((~images.mask.bool()).float()[:,None],(24,24)).flatten(1)>.5
                peaks,idx=readout(scores,projected,valid,model.bbox_embed)
                fixed,_=readout(scores,projected,valid,model.bbox_embed,True)
            er=float((native-replay).abs().max());ea=float((native.cpu()-expected_pred[step*16:step*16+len(native)]).abs().max())
            max_replay=max(max_replay,er);max_archive=max(max_archive,ea);assert er<1e-5 and ea<1e-5,(er,ea)
            preds['native'].append(native.cpu());preds['peaks'].append(peaks.cpu());preds['fixed_windows'].append(fixed.cpu());targets.append(gt);centers.append(idx.cpu())
            if step%8==0:print('PROGRESS',min((step+1)*16,len(manifest)),time.monotonic()-start,flush=True)
        for h in handles:h.remove()
        pred={k:torch.cat(v) for k,v in preds.items()};gt=torch.cat(targets)
        # Apply the same valid-image clipping to all candidates using archived bounds.
        bounds=ref['image_bounds'][ids]
        def clipped(v):
            shape=v.shape;v=v.reshape(len(v),-1,4);c=torch.cat((v[...,:2]-v[...,2:]/2,v[...,:2]+v[...,2:]/2),-1)
            c=torch.maximum(torch.minimum(c,bounds[:,None,[2,3,2,3]]),bounds[:,None,[0,1,0,1]])
            return torch.cat(((c[...,:2]+c[...,2:])/2,c[...,2:]-c[...,:2]),-1).reshape(shape)
        pred={k:clipped(v) for k,v in pred.items()}
        ni=iou_giou(pred['native'],gt,evaluation=True)[0];results={};ious={'native':ni}
        for k in ['peaks','fixed_windows']:
            pi=torch.stack([iou_giou(pred[k][:,j],gt,evaluation=True)[0] for j in range(3)],1);ious[k]=pi
            best=torch.maximum(ni,pi.amax(1));rescue=(ni<.5)&(best>=.5)
            results[k]=dict(oracle_correct=int((best>=.5).sum()),newly_recoverable=int(rescue.sum()),oracle_acc50=float((best>=.5).float().mean()*100),rescue_indices=torch.where(rescue)[0].tolist())
        report=dict(status='completed',samples=len(gt),native_correct=int((ni>=.5).sum()),results=results,
            max_native_replay_error=max_replay,max_archive_error=max_archive,seconds=time.monotonic()-start,
            gate=results['peaks']['newly_recoverable']>=10 and results['peaks']['newly_recoverable']>results['fixed_windows']['newly_recoverable'],
            scope='GT oracle coverage only, not deployable selection accuracy; frozen backbone, one forward, no training; existing train development images')
        torch.save(dict(pred=pred,iou=ious,target=gt,centers=torch.cat(centers)),out/'predictions.pt')
        (out/'results.json').write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)
        return float((ni>=.5).float().mean())
    ev.evaluate=run;ev.main(args)


if __name__=='__main__':main()
