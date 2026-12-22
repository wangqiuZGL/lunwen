"""Actual GPU functional/timing preflight, kept separate from formal admission.

The parent validates assets/review using CPU only, bounds one temporary worker,
and issues admission only from its completed measurements. Temporary models are
initialized afresh, discarded from the formal recipe, and never evaluated for
accuracy. No passed admission is fabricated to call the training driver.
"""
import argparse
import gc
import json
import math
import os
import random
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path
import torch
from torch.utils.data import DataLoader
from auxiliary_interface78 import AuxiliaryInterface78,optimizer_groups,stage_base_lr,stream_seed,effective_batch_factor
from backup_auxiliary78 import backup,snapshot_inputs
from budget_auxiliary78 import estimate_pilot
from process_deadline78 import run_bounded
from runtime_state78 import atomic_json,atomic_checkpoint,file_sha,rng_snapshot,restore_rng,input_digest,append_jsonl
from train_auxiliary78 import CODE_FILES,INIT_SHA,TRAIN_MANIFEST_SHA,locate,build_runtime,seed_all


def validate_cpu(spec_path,review_path):
    # This path intentionally makes no torch.cuda calls and needs no admission.
    from keeper_auxiliary78 import SOURCES
    review=json.loads(review_path.read_text(encoding='utf-8'))
    if not all(review.get(k) is True for k in ['review_completed','full_package_review_complete',
                                              'review_positive','gpu_sanity_admission']) or review.get('blocking'):
        raise ValueError('Completed full-package review granting GPU sanity is required')
    hashes={n:file_sha(Path(__file__).parent/n) for n in SOURCES}
    if any(review.get('source_sha256',{}).get('tools/'+n)!=v for n,v in hashes.items()):
        raise ValueError('Actual package differs from reviewed code')
    spec=json.loads(spec_path.read_text(encoding='utf-8'))
    needed={'config','init','spm','clip_bpe','train_manifest','train_annotations','val_annotations',
            'testA_annotations','testB_annotations','train_image_manifest','eval_image_manifest',
            'train_image_reference','canonical_pins','proposal'}
    if not needed<=set(spec['files']):raise ValueError('Complete recovered source/image manifests required')
    paths={n:locate(spec_path.parent,r['path']) for n,r in spec['files'].items()}
    for name,path in paths.items():
        info=spec['files'][name]
        if path.stat().st_size!=info['bytes'] or file_sha(path)!=info['sha256']:
            raise ValueError('Recovered asset changed: '+name)
    if file_sha(paths['init'])!=INIT_SHA or file_sha(paths['train_manifest'])!=TRAIN_MANIFEST_SHA:
        raise ValueError('Wrong initialization/original TRAIN selection')
    runtime=locate(spec_path.parent,spec['runtime'])
    patch=json.loads((runtime/'runtime78_patch.json').read_text(encoding='utf-8'))
    current={p.relative_to(runtime).as_posix():file_sha(p) for p in runtime.rglob('*.py')}
    if current!=patch['copied_python_sha256']:raise ValueError('Staged runtime changed')
    folder=locate(spec_path.parent,spec['data_root'])/'other/images/mscoco/images/train2014'
    train=json.loads(paths['train_image_manifest'].read_text(encoding='utf-8'))
    evaluation=json.loads(paths['eval_image_manifest'].read_text(encoding='utf-8'))
    reference=json.loads(paths['train_image_reference'].read_text(encoding='utf-8'))
    if train!=reference or len(train)!=3399 or len(evaluation)!=3000 or set(train)&set(evaluation):
        raise ValueError('Original training image bytes/evaluation inventory changed')
    for name,digest in dict(train,**evaluation).items():
        if file_sha(folder/name)!=digest:raise ValueError('Actual JPEG changed: '+name)
    return spec,paths,runtime,hashes


def loss_on(runtime,batch,step,epoch):
    image,texts,gt,mask=batch[:4]
    if not bool(torch.isfinite(gt).all()) or not bool((gt[:,2:]>0).all()):
        raise ValueError('Invalid clean preflight GT')
    image=image.to('cuda');gt=gt.cuda();mask=mask.cuda()
    model=runtime['model'];interface=model.auxiliary78
    with torch.cuda.amp.autocast(dtype=torch.bfloat16):
        values=model(image.tensors,image.mask,texts,training=True,enable_ref_mim=False,
                     enable_ref_mlm=False,global_step=epoch*math.ceil(24125/(8 if epoch<2 else 16))+step)
    pred,contrast,scores,seg=values[:4]
    parts=runtime['one_ref_loss'](runtime['args'],pred.float(),gt,mask,contrast,
                                visu_sim=interface.mask_logits(scores),seg_mask=seg)
    loss=sum(v for k,v in parts.items() if k.startswith('loss_'))
    if not bool(torch.isfinite(loss)):raise FloatingPointError('Nonfinite preflight loss')
    return loss,pred,scores


def initial_parity(runtime,batch,out):
    model=runtime['model'];original=model.auxiliary78
    if float(original.log_scale)!=0. or float(original.bias)!=0.:raise ValueError('M must start at identity')
    initial_rng=rng_snapshot();baseline_grad={};baseline_outputs=None
    max_gradient_error=0.;max_output_error=0.;count=0
    try:
        for arm in ['N','M']:
            model.auxiliary78=AuxiliaryInterface78('N').cuda() if arm=='N' else original
            model.auxiliary78.set_full_stage(True)
            restore_rng(initial_rng);model.zero_grad(set_to_none=True)
            append_jsonl(out/'temporary_work.jsonl',dict(event='parity_forward_started',arm=arm,queries=len(batch[2])))
            loss,pred,scores=loss_on(runtime,batch,1,2)
            outputs=[loss.detach().float().cpu(),pred.detach().float().cpu(),scores.detach().float().cpu()]
            loss.backward()
            if arm=='N':
                baseline_outputs=outputs
                baseline_grad={n:p.grad.detach().cpu().clone() for n,p in model.named_parameters()
                               if not n.startswith('auxiliary78.') and p.grad is not None}
                if not baseline_grad:raise ValueError('No actual model gradients')
            else:
                for actual,expected in zip(outputs,baseline_outputs):
                    max_output_error=max(max_output_error,float((actual-expected).abs().max()))
                    if not torch.allclose(actual,expected,atol=1e-6,rtol=1e-5):raise AssertionError('N/M initial output mismatch')
                actual_names={n for n,p in model.named_parameters() if not n.startswith('auxiliary78.') and p.grad is not None}
                if actual_names!=set(baseline_grad):raise AssertionError('N/M gradient participation differs')
                for name,parameter in model.named_parameters():
                    if name not in baseline_grad:continue
                    actual=parameter.grad.detach().cpu();expected=baseline_grad[name]
                    max_gradient_error=max(max_gradient_error,float((actual-expected).abs().max()));count+=1
                    if not torch.allclose(actual,expected,atol=1e-6,rtol=1e-5):raise AssertionError('N/M initial gradient mismatch: '+name)
            append_jsonl(out/'temporary_work.jsonl',dict(event='parity_forward_backward_completed',arm=arm,queries=len(batch[2]),optimizer_updates=0))
            del loss,pred,scores,outputs
    finally:
        model.auxiliary78=original;model.zero_grad(set_to_none=True);restore_rng(initial_rng)
    return dict(status='actual_model_initial_parity_passed',base_parameter_gradients_compared=count,
        max_output_error=max_output_error,max_gradient_error=max_gradient_error,
        prospective_atol=1e-6,prospective_rtol=1e-5,extra_forward_queries=2*len(batch[2]),optimizer_updates=0)


def profile_stage(spec_path,spec,paths,source,arm,epoch,out):
    start=time.monotonic()
    runtime=build_runtime(spec_path,spec,paths,source,780001,arm)
    torch.cuda.synchronize();build_seconds=time.monotonic()-start
    model=runtime['model'];interface=model.auxiliary78;frozen=epoch<2
    model.beit3.requires_grad_(not frozen);interface.set_full_stage(not frozen)
    runtime['args'].use_box_mask_constraints=not frozen
    optimizer=torch.optim.AdamW(optimizer_groups(model,interface,stage_base_lr(epoch)))
    micro,acc=(8,4) if frozen else (16,2)
    seed_all(stream_seed(780001,'model_train',epoch));model.train();optimizer.zero_grad(set_to_none=True)
    order=list(range(len(runtime['train'])));random.Random(stream_seed(780001,'sampler',epoch)).shuffle(order)
    loader=DataLoader(runtime['train'],batch_size=micro,sampler=order,num_workers=2,
        collate_fn=runtime['collate_fn'],persistent_workers=False,prefetch_factor=2,
        generator=torch.Generator().manual_seed(stream_seed(780001,'worker_augmentation',epoch)))
    parity=None
    # Separate iterator for parity; restores the training-model parent RNG.
    if not frozen:
        parity_iterator=iter(loader);parity_batch=next(parity_iterator)
        parity=initial_parity(runtime,parity_batch,out)
        del parity_iterator,parity_batch
        seed_all(stream_seed(780001,'model_train',epoch))
        # Iterator generator state was consumed by the parity loader. Restore
        # it so timing uses the same worker seed as the actual formal stage.
        loader.generator.manual_seed(stream_seed(780001,'worker_augmentation',epoch))
    torch.cuda.synchronize();started=time.monotonic();updates=0
    iterator=iter(loader)
    for step in range(1,33):
        batch=next(iterator);image,texts,gt,mask=batch[:4]
        digest=input_digest(image,texts,gt,mask)
        ids=[runtime['manifest'][i]['source_index'] for i in order[(step-1)*micro:step*micro]]
        append_jsonl(out/'temporary_inputs.jsonl',dict(arm=arm,epoch=epoch+1,microstep=step,
            source_ids=ids,input_sha256=digest,queries=len(gt),temporary_not_retained=True))
        loss,pred,scores=loss_on(runtime,batch,step,epoch)
        (loss*effective_batch_factor(step,micro,acc,24125,len(gt))).backward()
        if step%acc==0:
            optimizer.step();optimizer.zero_grad(set_to_none=True);updates+=1
            append_jsonl(out/'temporary_work.jsonl',dict(event='temporary_optimizer_update',arm=arm,
                stage='frozen' if frozen else 'full',update=updates,microstep=step,
                scalar_post_update={n:str(float(p.detach())) for n,p in interface.named_parameters()}))
            interface.validate_scalars()
        del loss,pred,scores,batch
    torch.cuda.synchronize();seconds=time.monotonic()-started
    del iterator,loader
    if any(not bool(torch.isfinite(p).all()) for p in model.parameters()):
        raise FloatingPointError('Nonfinite actual model parameter after temporary updates')
    # Same full model/AdamW/RNG tensor payload types as the formal checkpoint.
    # Explicitly NOT a training-driver checkpoint and cannot be branched from.
    checkpoint=out/('temporary_'+arm+'.pth')
    started=time.monotonic()
    atomic_checkpoint(checkpoint,dict(temporary_discarded_profile_only=True,arm=arm,
        model=model.state_dict(),optimizer=optimizer.state_dict(),rng=rng_snapshot(),
        physical_temporary_updates=updates,no_retained_training_history=True))
    write=time.monotonic()-started
    started=time.monotonic();loaded=torch.load(checkpoint,map_location='cpu',weights_only=False)
    if not loaded['temporary_discarded_profile_only']:raise AssertionError('Wrong timing snapshot')
    del loaded;load=time.monotonic()-started
    started=time.monotonic();digest=file_sha(checkpoint);hash_seconds=time.monotonic()-started
    timing=dict(microbatches=32,queries=32*micro,updates=updates,seconds=seconds,build_seconds=build_seconds,
        checkpoint_write_seconds=write,checkpoint_load_seconds=load,checkpoint_hash_seconds=hash_seconds,
        checkpoint_bytes=checkpoint.stat().st_size,checkpoint_sha256=digest,initial_parity=parity)
    del optimizer
    return runtime,timing,checkpoint


def worker(cli):
    # Parent has verified all actual assets and exact reviewed code before the
    # conservative timer started, so this worker needs no fake formal admission.
    spec=json.loads(cli.input_spec.read_text(encoding='utf-8'))
    paths={n:locate(cli.input_spec.parent,r['path']) for n,r in spec['files'].items()}
    source=locate(cli.input_spec.parent,spec['runtime'])
    listing=subprocess.run(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits'],
        stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,check=True,timeout=15)
    if listing.stdout.strip():raise RuntimeError('Another CUDA process already occupies GPU; do not kill it')
    if not torch.cuda.is_available() or torch.cuda.device_count()!=1 or not torch.cuda.is_bf16_supported():
        raise RuntimeError('One actual BF16-capable logical CUDA GPU is required')
    torch.cuda.reset_peak_memory_stats()
    atomic_json(cli.out/'actual_environment.json',dict(gpu=torch.cuda.get_device_name(0),
        torch=torch.__version__,cuda=torch.version.cuda,cudnn=torch.backends.cudnn.version(),
        physical_timer_started_at=cli.started_at,scope='Timer starts conservatively before worker launch/first GPU operation'))
    runtime,frozen,small=profile_stage(cli.input_spec,spec,paths,source,'N',0,cli.out)
    del runtime;gc.collect();torch.cuda.empty_cache()
    runtime,full,large=profile_stage(cli.input_spec,spec,paths,source,'M',2,cli.out)
    if frozen['updates']!=8 or full['updates']!=16:raise AssertionError('Wrong temporary update budget')
    from datasets import build_dataset
    dataset=build_dataset('val',runtime['args']);dataset.images=dataset.images[:32]
    model=runtime['model'];model.eval()
    loader=DataLoader(dataset,batch_size=16,shuffle=False,num_workers=2,collate_fn=runtime['collate_fn'],
                      generator=torch.Generator().manual_seed(780043))
    torch.cuda.synchronize();started=time.monotonic();seen=0
    with torch.no_grad():
        for batch in loader:
            image,texts=batch[:2];image=image.to('cuda')
            predictions=model(image.tensors,image.mask,texts)[0]
            if not bool(torch.isfinite(predictions).all()):raise FloatingPointError('Nonfinite unscored validation forward')
            seen+=len(predictions)
            del predictions,batch
    torch.cuda.synchronize();evaluation=time.monotonic()-started
    if seen!=32:raise AssertionError('Incomplete unscored evaluation timing')
    peak=torch.cuda.max_memory_allocated();del model,runtime,loader;gc.collect();torch.cuda.empty_cache()
    # Upload a real full-state temporary sample; no synthetic speed is admitted.
    payload=cli.out/'temporary_checkpoint_payload';payload.mkdir()
    shutil.move(str(large),str(payload/large.name))
    atomic_json(payload/'TEMPORARY_ONLY.json',dict(retained_training=False,formal_checkpoint=False))
    archive=cli.out/'temporary_checkpoint_payload.tar.gz';receipt=cli.out/'temporary_backup_receipt.json'
    uploaded=backup(payload,archive,cli.oss_cli,cli.sample_backup_destination,receipt)
    measurements=dict(frozen_32_micro_seconds=frozen['seconds'],full_32_micro_seconds=full['seconds'],
        eval_32_queries_seconds=evaluation,max_build_seconds=max(frozen['build_seconds'],full['build_seconds']),
        checkpoint_write_seconds=max(frozen['checkpoint_write_seconds'],full['checkpoint_write_seconds']),
        checkpoint_load_seconds=max(frozen['checkpoint_load_seconds'],full['checkpoint_load_seconds']),
        checkpoint_hash_seconds=max(frozen['checkpoint_hash_seconds'],full['checkpoint_hash_seconds']),
        compression_upload_seconds=uploaded['seconds'])
    atomic_json(cli.out/'actual_measurements.json',dict(status='completed_actual_gpu_preflight',
        measurements=measurements,frozen=frozen,full=full,temporary_optimizer_updates=24,
        additional_parity_forward_queries=32,unscored_validation_queries=seen,
        peak_allocated_bytes=peak,checkpoint_backup_receipt_sha256=file_sha(receipt),
        scope='Actual GPU temporary functional/timing checks only; fresh full-stage init used for timing, '
              'not warmup-derived scientific training. No accuracy, model selection or retained optimizer updates.'))


def main():
    p=argparse.ArgumentParser()
    for name in ['input-spec','out','oss-cli']:p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--full-package-review',type=Path)
    p.add_argument('--sample-backup-destination',required=True)
    p.add_argument('--records-backup-destination')
    p.add_argument('--worker',action='store_true');p.add_argument('--started-at',type=float)
    cli=p.parse_args();cli.input_spec=cli.input_spec.resolve();cli.out=cli.out.resolve()
    cli.oss_cli=cli.oss_cli.resolve()
    if cli.worker:
        if cli.started_at is None:raise ValueError('Parent timer required')
        worker(cli);return
    if os.name!='posix':raise RuntimeError('GPU preflight requires POSIX bounded worker')
    if cli.full_package_review is None:raise ValueError('Actual full-package review required')
    if not cli.records_backup_destination:raise ValueError('Preflight records backup destination required')
    if cli.records_backup_destination==cli.sample_backup_destination:
        raise ValueError('Sample and records backups must have distinct object names')
    spec,paths,source,hashes=validate_cpu(cli.input_spec,cli.full_package_review)
    cli.out.mkdir(parents=True,exist_ok=False)
    started=time.time()
    args=[sys.executable,str(Path(__file__).resolve()),'--worker','--input-spec',str(cli.input_spec),
          '--out',str(cli.out),'--oss-cli',str(cli.oss_cli),'--sample-backup-destination',cli.sample_backup_destination,
          '--started-at',str(started)]
    def interrupted(number,frame):raise InterruptedError('Preflight parent signal '+str(number))
    signal.signal(signal.SIGTERM,interrupted);signal.signal(signal.SIGINT,interrupted)
    error=None;report=None;backup_error=None
    records_receipt=cli.out.with_name(cli.out.name+'.records_backup_receipt.json')
    try:
        # Snapshot preparation is in the same all-endings preservation scope.
        source_copy=cli.out/'sources';source_copy.mkdir()
        for name in hashes:shutil.copy2(Path(__file__).parent/name,source_copy/name)
        shutil.copy2(cli.input_spec,cli.out/'input_spec.snapshot.json')
        shutil.copy2(cli.full_package_review,cli.out/'full_package_review.snapshot.json')
        snapshot_inputs(cli.input_spec,cli.out)
        atomic_json(cli.out/'preflight_status.json',dict(status='temporary_worker_starting',first_gpu_started_at=started,
            input_spec_sha256=file_sha(cli.input_spec),full_package_review_sha256=file_sha(cli.full_package_review),
            worker_cutoff=started+600,records_backup_cutoff=started+900,
            note='Outcome-blind split of original900s subcap; no extra GPU/profile time on failure'))
        # Leave at least300s of the existing900s for every-ending records/state
        # preservation. No extension of the fixed preflight or7200s total cap.
        run_bounded(args,cli.out/'worker.log',cli.out/'worker_events.jsonl',started+600)
        report=json.loads((cli.out/'actual_measurements.json').read_text(encoding='utf-8'))
        if report['status']!='completed_actual_gpu_preflight' or report['temporary_optimizer_updates']!=24:
            raise ValueError('Incomplete real measurements')
        budget=estimate_pilot(report['measurements'],time.time()-started)
        atomic_json(cli.out/'budget_before_records_backup.json',budget)
        atomic_json(cli.out/'preflight_status.json',dict(status='functional_measurements_completed_records_backup_pending',
            first_gpu_started_at=started,preliminary_budget_fits=budget['fits_fixed_hard_cap'],training_admitted=False))
    except Exception as caught:
        error=repr(caught)
        atomic_json(cli.out/'preflight_status.json',dict(status='failed_no_training_admission',error=error,
            first_gpu_started_at=started,partial_temporary_work_may_exist=True))
    finally:
        # Further TERM/INT cannot interrupt preservation halfway; the owned
        # archive child is still forcibly bounded by the original900s deadline.
        signal.signal(signal.SIGTERM,signal.SIG_IGN);signal.signal(signal.SIGINT,signal.SIG_IGN)
        archive=cli.out.with_name(cli.out.name+'.records.tar.gz')
        backup_args=[sys.executable,str(Path(__file__).parent/'backup_auxiliary78.py'),
            '--root',str(cli.out),'--archive',str(archive),'--oss-cli',str(cli.oss_cli),
            '--destination',cli.records_backup_destination,'--receipt',str(records_receipt),
            '--exclude-backed-up-sample']
        try:
            run_bounded(backup_args,cli.out/'records_backup.log',cli.out/'records_backup_events.jsonl',started+900)
            receipt=json.loads(records_receipt.read_text(encoding='utf-8'))
            if receipt['status']!='archive_uploaded_success200':raise ValueError('Records upload not verified')
        except Exception as caught:backup_error=repr(caught)
    if error is None and backup_error is None:
        # All archival work consumes actual preflight elapsed time. Only now
        # can real measurement success grant a formal pilot admission.
        budget=estimate_pilot(report['measurements'],time.time()-started)
        atomic_json(cli.out/'budget_from_actual_measurements.json',budget)
        if not budget['fits_fixed_hard_cap']:
            atomic_json(cli.out/'preflight_status.json',dict(status='real_measurement_does_not_fit_fixed_resource_cap',
                first_gpu_started_at=started,scientific_negative_result=False,training_admitted=False))
        else:
            issue_admission(cli,started,hashes,budget,records_receipt)
    atomic_json(cli.out.with_name(cli.out.name+'.final.json'),dict(
        status='failed_no_training_admission' if error or backup_error else json.loads((cli.out/'preflight_status.json').read_text(encoding='utf-8'))['status'],
        error=error,records_backup_error=backup_error,
        records_backup_status='verified_upload200' if backup_error is None else 'failed_keep_local_records',
        records_backup_receipt_sha256=file_sha(records_receipt) if records_receipt.exists() else None,
        execution_admission_exists=(cli.out/'execution_admission.json').exists(),finished_wall=time.time()))
    if error or backup_error:raise SystemExit(1)


def issue_admission(cli,started,hashes,budget,records_receipt):
        admission=dict(status='gpu_preflight_and_budget_passed',resource_stage='pilot',
            first_gpu_started_at=started,deadline=started+7200,
            compute_cutoff=started+7200-budget['backup_reserve_seconds'],
            input_spec_sha256=file_sha(cli.input_spec),full_package_review_sha256=file_sha(cli.full_package_review),
            preflight_report=str((cli.out/'actual_measurements.json').resolve()),
            preflight_report_sha256=file_sha(cli.out/'actual_measurements.json'),
            preflight_records_backup_receipt=str(records_receipt.resolve()),
            preflight_records_backup_receipt_sha256=file_sha(records_receipt),
            execution_sources_sha256={n:hashes[n] for n in CODE_FILES},
            orchestration_sources_sha256={n:v for n,v in hashes.items() if n not in CODE_FILES},
            allowed_phases=[dict(domain=780001,arm=a,stop_epoch=e) for a,e in [('N',2),('N',3),('M',3)]],
            allowed_evaluations=[dict(domain=780001,arm=a,epoch=3,split='val') for a in ['N','M']],
            temporary_updates=24,scientific_claim_supported=False)
        atomic_json(cli.out/'execution_admission.json',admission)
        atomic_json(cli.out/'preflight_status.json',dict(status='real_function_and_budget_passed_pilot_only',
            first_gpu_started_at=started,execution_admission_sha256=file_sha(cli.out/'execution_admission.json')))


if __name__=='__main__':main()
