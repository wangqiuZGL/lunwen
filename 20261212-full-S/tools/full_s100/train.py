"""Full-data S only: 10 frozen + best-warm -> fresh 20 full epochs.

Single-GPU no-drop weighted-tail adaptation; no test-based selection.
Old experiment78 sources/checkpoints are never overwritten.
"""
import argparse
import gc
import json
import math
import random
import signal
import sys
import time
from pathlib import Path
import torch
from torch.utils.data import DataLoader
from full_s100.runtime import build_runtime
from train_auxiliary78 import seed_all,locate
from auxiliary_interface78 import stream_seed,optimizer_groups
from runtime_state78 import (atomic_json,atomic_checkpoint,file_sha,json_sha,rng_snapshot,
    restore_rng,append_jsonl,input_digest,reconcile_journal)

DOMAIN=1212001
STOP=False
def stopped(n,f):
    global STOP
    STOP=True

def load(p):return json.loads(Path(p).read_text(encoding='utf-8'))

def schedule(stage,epoch):
    return (2.5e-4 if stage=='warm' else 3e-5)*.5*(1+math.cos(math.pi*epoch/(10 if stage=='warm' else 20)))

def loader(runtime,stage,epoch,validation=False,split='val'):
    from datasets import build_dataset
    if validation:
        dataset=build_dataset(split,runtime['args']);order=list(range(len(dataset)));micro=32
    else:
        dataset=runtime['train'];order=list(range(len(dataset)))
        random.Random(stream_seed(DOMAIN,stage+'_sampler',epoch)).shuffle(order)
        micro=64 if stage=='warm' else 32
    return DataLoader(dataset,batch_size=micro,sampler=order,num_workers=4,
        collate_fn=runtime['collate_fn'],prefetch_factor=2,pin_memory=True,
        generator=torch.Generator().manual_seed(stream_seed(DOMAIN,stage+'_workers',epoch))),order

def loss_on(runtime,batch,step):
    image,text,gt,mask=batch[:4]
    if not torch.isfinite(gt).all() or not (gt[:,2:]>0).all():raise ValueError('Invalid TRAIN GT; no filtering')
    image=image.to('cuda');gt=gt.cuda();mask=mask.cuda()
    with torch.cuda.amp.autocast(dtype=torch.bfloat16):
        outputs=runtime['model'](image.tensors,image.mask,text,training=True,
            enable_ref_mim=False,enable_ref_mlm=False,global_step=step)
    pred,contrast,scores,seg=outputs[:4]
    parts=runtime['one_ref_loss'](runtime['args'],pred.float(),gt,mask,contrast,
        visu_sim=runtime['model'].auxiliary78.mask_logits(scores),seg_mask=seg)
    value=sum(v for k,v in parts.items() if k.startswith('loss_'))
    if not torch.isfinite(value):raise FloatingPointError('Nonfinite loss')
    return value

def validate(runtime,stage,epoch,split='val',out=None,checkpoint_sha=None):
    from evaluate_auxiliary78 import raw_native_target
    from utils.eval_utils import trans_vg_eval_test_iou
    if out is not None and out.exists():
        result=out/'results.json'
        if result.exists():
            prior=load(result)
            if (prior.get('status')=='completed' and prior.get('checkpoint_sha256')==checkpoint_sha
                and prior.get('predictions_sha256')==file_sha(out/'predictions.pt')
                and prior.get('manifest_sha256')==file_sha(out/'manifest.json')):return prior['metrics']
            raise ValueError('Existing completed evaluation identity or bytes differ')
        if out.is_symlink() or out.name not in ['selected_val','selected_testA','selected_testB']:raise ValueError('Unowned incomplete split')
        out.rename(out.with_name(out.name+'.incomplete.'+str(time.time_ns())))
    model=runtime['model'];model.eval();batches,_=loader(runtime,stage,epoch,True,split)
    seen=correct=0;ious=[];predictions=[];targets=[];started=time.monotonic()
    with torch.no_grad():
        for batch in batches:
            if STOP:raise InterruptedError('User stop in validation')
            image,text,gt=batch[:3]
            expected=torch.stack([raw_native_target(batches.dataset.images[i]) for i in range(seen,seen+len(gt))])
            if float((gt-expected).abs().max())>1e-6:raise ValueError('Raw validation GT differs')
            image=image.to('cuda');pred=model(image.tensors,image.mask,text)[0]
            if not torch.isfinite(pred).all():raise FloatingPointError('Nonfinite validation boxes')
            count,iou=trans_vg_eval_test_iou(pred,gt.cuda());correct+=int(count);seen+=len(gt);ious.append(iou.cpu())
            if out is not None:predictions.append(pred.cpu());targets.append(gt)
    if seen!={'val':10758,'testA':5726,'testB':4889}[split]:raise ValueError('Incomplete full evaluation')
    iou=torch.cat(ious)
    if correct!=int((iou>=.5).sum()):raise ValueError('Native metric mismatch')
    metrics=dict(acc50=100*correct/seen,acc75=100*int((iou>=.75).sum())/seen,
        box_miou=100*float(iou.double().mean()),queries=seen,seconds=time.monotonic()-started)
    if out is not None:
        out.mkdir(exist_ok=False)
        atomic_checkpoint(out/'predictions.pt',dict(pred=torch.cat(predictions),target=torch.cat(targets),iou=iou))
        atomic_json(out/'manifest.json',[dict(source_index=i,image=row[0],original_size=row[1],raw_xywh=list(map(float,row[2])),phrase=row[3]) for i,row in enumerate(batches.dataset.images)])
        atomic_json(out/'results.json',dict(status='completed',split=split,correct_count=correct,metrics=metrics,
            checkpoint_sha256=checkpoint_sha,predictions_sha256=file_sha(out/'predictions.pt'),manifest_sha256=file_sha(out/'manifest.json')))
    return metrics

def optimizer(runtime,stage,epoch):
    model=runtime['model'];full=stage=='full'
    model.beit3.requires_grad_(full);model.auxiliary78.set_full_stage(full)
    runtime['args'].use_box_mask_constraints=full
    return torch.optim.AdamW(optimizer_groups(model,model.auxiliary78,schedule(stage,epoch)))

def open_runtime(spec_path):
    spec=load(spec_path);paths={k:locate(spec_path.parent,v['path']) for k,v in spec['files'].items()}
    for k,v in spec['files'].items():
        if paths[k].stat().st_size!=v['bytes'] or file_sha(paths[k])!=v['sha256']:raise ValueError('Input changed '+k)
    if file_sha(paths['train_annotations'])!='8d0bbb091cb587bc43e81d50f5b230804997de0726a9e1e1d73455e44cf484ac':raise ValueError('Wrong raw TRAIN')
    pins=dict(init='6bd34b5c94c5eb8f887756db0ac6c65e0a8ecc8d55fb08e3099e8f55838c1818',
        train_manifest='97029b09e631bc48b4fd4121f2ecab5c6e78db8f4fa0f472e0a0c18cd9ac6c8f',
        val_annotations='621e76dc1edac57908277297238e2b315e69ea9274d1983fb8c24390c4cf04c4',
        testA_annotations='3da03ed4c6530f321108ceeb0ef6da232ee8ded83245e81b4d233d49fc1e34f1',
        testB_annotations='711c7a8c89775be442337fa3a06b5253ff857eca07d8737aa2258ba6bac1fe2d')
    for name,h in pins.items():
        if file_sha(paths[name])!=h:raise ValueError('Not canonical source '+name)
    source=locate(spec_path.parent,spec['runtime']);patch=load(source/'runtime78_patch.json')
    if paths['native_patch'].resolve()!=(source/'runtime78_patch.json').resolve():raise ValueError('Unbound native runtime patch')
    if {p.relative_to(source).as_posix():file_sha(p) for p in source.rglob('*.py')}!=patch['copied_python_sha256']:raise ValueError('Native code changed')
    split_root=locate(spec_path.parent,spec['split_root'])
    for split in ['val','testA','testB']:
        if paths[split+'_annotations'].resolve()!=(split_root/'unc+'/('unc+_'+split+'.pth')).resolve():raise ValueError('Wrong canonical evaluation split')
    train_names=set(load(paths['train_image_manifest']));evaluation=load(paths['eval_image_manifest'])
    if len(evaluation)!=3000 or train_names&set(evaluation):raise ValueError('Train/evaluation image leakage')
    image_root=locate(spec_path.parent,spec['data_root'])/'other/images/mscoco/images/train2014'
    if file_sha(paths['eval_image_manifest'])!='12a8fe3349b723ea98d11f32cc709b64aef459f38a7b67b3dd3b8992f3a5d2b4':raise ValueError('Wrong eval image pins')
    for name,h in evaluation.items():
        if file_sha(image_root/name)!=h:raise ValueError('Evaluation JPEG mismatch '+name)
    return build_runtime(spec_path,spec,paths,source,DOMAIN,'S')

def main():
    p=argparse.ArgumentParser();p.add_argument('--spec',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--review',type=Path,required=True);p.add_argument('--admission',type=Path,required=True)
    p.add_argument('--resume',type=Path);a=p.parse_args();a.spec=a.spec.resolve();a.out=a.out.resolve()
    review=load(a.review);admission=load(a.admission)
    if not review.get('full_s100_training_code_admission') or review.get('blocking'):raise ValueError('Fresh code review required')
    root=Path(__file__).resolve().parents[2]
    for name,h in review['source_sha256'].items():
        if file_sha(root/name)!=h:raise ValueError('Source changed '+name)
    if (admission.get('status')!='actual_full_s100_smoke_and_budget_passed' or admission['spec_sha256']!=file_sha(a.spec)
        or admission['review_sha256']!=file_sha(a.review) or time.time()>=admission['compute_cutoff']):raise ValueError('Actual unexpired resource admission required')
    if a.resume and a.resume.resolve()!=a.out/'latest.pth':raise ValueError('Only own latest may resume')
    if a.out.exists() and not a.resume:raise FileExistsError('No automatic overwrite/retry')
    a.out.mkdir(exist_ok=bool(a.resume));signal.signal(signal.SIGTERM,stopped);signal.signal(signal.SIGINT,stopped)
    torch.set_num_threads(4);runtime=open_runtime(a.spec);model=runtime['model']
    protocol=dict(scope_id='full-S-20261212/v1',arm='S',images=16992,queries=120191,warm_epochs=10,full_epochs=20,
        global_batch=dict(warm=512,full=192),micro=dict(warm=64,full=32),tail='no padding/no drop; actual sample weighted',
        precision='BF16 forward FP32 losses, no scaler',crop='target preserving shared with previous S, differs from original',
        selection='full validation Acc50 each epoch, earliest wins ties; tests unused',spec_sha256=file_sha(a.spec),
        source_sha256=review['source_sha256'],initial_backbone_sha=runtime['initial_backbone_sha'],
        environment=dict(torch=torch.__version__,cuda=torch.version.cuda,cudnn=torch.backends.cudnn.version(),
            device=torch.cuda.get_device_name(0),cudnn_tf32=torch.backends.cudnn.allow_tf32,
            matmul_tf32=torch.backends.cuda.matmul.allow_tf32,cudnn_benchmark=torch.backends.cudnn.benchmark))
    atomic_json(a.out/'protocol.json',protocol)
    state=torch.load(a.resume,map_location='cpu',weights_only=False) if a.resume else None
    if state and state['protocol']!=protocol:raise ValueError('Resume protocol differs')
    if state:model.load_state_dict(state['model'],strict=True)
    history=state['history'] if state else [];stage=state['stage'] if state else 'warm'
    epoch=state['epoch'] if state else 0;consumed=state['next_step'] if state else 0
    best=state['best'] if state else dict(warm=None,full=None);selection=state.get('warm_selection') if state else None
    trace_count=state['trace_records'] if state else 0;update_count=state['update_records'] if state else 0
    traces,trace_orphans=reconcile_journal(a.out/'train_trace.jsonl',trace_count)
    _,update_orphans=reconcile_journal(a.out/'updates.jsonl',update_count)
    if a.resume:append_jsonl(a.out/'resume_events.jsonl',dict(checkpoint_sha256=file_sha(a.resume),trace_orphans=trace_orphans,
        update_orphans=update_orphans,possible_unlogged_update_after_unclean_stop=True,wall=time.time()))
    past={(v['stage'],v['epoch'],v['step']):v for v in traces};opt=None
    def save(next_step,updates,validation_pending=False):
        value=dict(protocol=protocol,model=model.state_dict(),optimizer=opt.state_dict(),stage=stage,epoch=epoch,
            next_step=next_step,updates=updates,history=history,best=best,warm_selection=selection,
            rng=rng_snapshot(),trace_records=trace_count,update_records=update_count,validation_pending=validation_pending)
        atomic_checkpoint(a.out/'latest.pth',value)
    try:
        while stage in ('warm','full'):
            limit=10 if stage=='warm' else 20
            if epoch==limit:
                if stage=='full':break
                chosen=torch.load(a.out/'best_warm.pth',map_location='cpu',weights_only=False)
                model.load_state_dict(chosen['model'],strict=True);selection=dict(epoch=chosen['epoch'],acc50=chosen['metrics']['acc50'],sha256=file_sha(a.out/'best_warm.pth'),physically_completed_warm_epochs=10)
                del chosen;stage='full';epoch=0;consumed=0;opt=None;state=None
                atomic_json(a.out/'warm_selection.json',selection)
            if opt is None:
                opt=optimizer(runtime,stage,epoch)
                if state and state['stage']==stage:opt.load_state_dict(state['optimizer'])
            for group in opt.param_groups:
                if group['role78']=='base':group['lr']=schedule(stage,epoch)
            seed_all(stream_seed(DOMAIN,stage+'_train',epoch));batches,order=loader(runtime,stage,epoch)
            micro=64 if stage=='warm' else 32;batch_size=512 if stage=='warm' else 192;acc=batch_size//micro
            updates=state['updates'] if state else 0;seen=min(consumed*micro,120191);model.train();opt.zero_grad(set_to_none=True)
            started=time.monotonic()
            if not consumed:save(0,updates)
            for step,batch in enumerate(batches,1):
                digest=input_digest(*batch[:4]);key=(stage,epoch,step)
                if step<=consumed:
                    if key not in past or past[key]['input_sha256']!=digest:raise ValueError('Resume replay differs')
                    continue
                if consumed and step==consumed+1:restore_rng(state['rng'])
                if (step-1)%acc==0 and (STOP or time.time()>=admission['compute_cutoff']):save(step-1,updates);raise InterruptedError('User stop or cutoff')
                append_jsonl(a.out/'train_trace.jsonl',dict(stage=stage,epoch=epoch,step=step,input_sha256=digest,queries=len(batch[2])));trace_count+=1
                start=((step-1)//acc)*batch_size;window=min(batch_size,120191-start)
                loss=loss_on(runtime,batch,epoch*len(batches)+step);(loss*(len(batch[2])/window)).backward();seen+=len(batch[2])
                if step%acc==0 or step==len(batches):
                    opt.step();opt.zero_grad(set_to_none=True);updates+=1;model.auxiliary78.validate_scalars()
                    append_jsonl(a.out/'updates.jsonl',dict(stage=stage,epoch=epoch,update=updates,loss=float(loss),scale=float(model.auxiliary78.positive_scale()),bias=float(model.auxiliary78.bias)));update_count+=1
                    if updates%32==0 or step==len(batches) or STOP:save(step,updates,step==len(batches))
                    if STOP:raise InterruptedError('User stop checkpointed')
                if step%128==0:print('TRAIN_S100',stage,epoch+1,step,len(batches),float(loss),flush=True)
            expected=math.ceil(120191/batch_size)
            if seen!=120191 or updates!=expected:raise ValueError('Incomplete epoch exposure')
            metrics=validate(runtime,stage,epoch)
            if best[stage] is None or metrics['acc50']>best[stage]['acc50']:
                atomic_checkpoint(a.out/('best_'+stage+'.pth'),dict(model=model.state_dict(),protocol=protocol,stage=stage,epoch=epoch+1,metrics=metrics,warm_selection=selection))
                best[stage]=dict(epoch=epoch+1,acc50=metrics['acc50'])
            history.append(dict(stage=stage,epoch=epoch+1,queries=seen,updates=updates,metrics=metrics,seconds=time.monotonic()-started))
            epoch+=1;consumed=0;state=None;save(0,0);atomic_json(a.out/'progress.json',dict(history=history,best=best,warm_selection=selection))
        atomic_json(a.out/'status.json',dict(status='training_completed_full_test_evaluation_pending',history=history,best=best,warm_selection=selection))
        selected=torch.load(a.out/'best_full.pth',map_location='cpu',weights_only=False)
        if selected['epoch']!=best['full']['epoch'] or selected['metrics']['acc50']!=best['full']['acc50']:raise ValueError('Wrong validation-selected model')
        selected_sha=file_sha(a.out/'best_full.pth');model.load_state_dict(selected['model'],strict=True);del selected
        atomic_json(a.out/'selected_model_lock.json',dict(path='best_full.pth',sha256=selected_sha,best=best['full'],test_metrics_used_for_selection=False))
        tests={split:validate(runtime,'full',20,split,a.out/('selected_'+split),selected_sha) for split in ['val','testA','testB']}
        if file_sha(a.out/'best_full.pth')!=selected_sha:raise ValueError('Selected model changed')
        atomic_json(a.out/'status.json',dict(status='completed_best_full_model_val_testA_testB',history=history,best=best,warm_selection=selection,metrics=tests))
    except BaseException as e:
        atomic_json(a.out/'status.json',dict(status='stopped_or_failed_keep_latest',error=repr(e),history=history,best=best));raise

if __name__=='__main__':main()
