"""Fixed experiment78 training phases. Requires reviewed, real resource admission.

This driver never evaluates dev/test or chooses a checkpoint by accuracy.
"""
import argparse
import importlib.util
import json
import math
import random
import signal
import sys
import time
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from auxiliary_interface78 import (ARMS, AuxiliaryInterface78, stream_seed, optimizer_groups,
    update_base_lr, stage_base_lr, effective_batch_factor, score_norm_weight, seed_provenance)
from target_preserving_crop78 import TargetPreservingRandomSizeCrop
from runtime_state78 import (file_sha, json_sha, atomic_json, atomic_checkpoint, rng_snapshot,
    restore_rng, tensor_sha, input_digest, append_jsonl, reconcile_journal)

INIT_SHA = '6bd34b5c94c5eb8f887756db0ac6c65e0a8ecc8d55fb08e3099e8f55838c1818'
TRAIN_MANIFEST_SHA = 'b2e4035877335b4ae68fb0feef62811a420d815042d6f2d73f675581a0b74a8e'
DOMAINS = (780001, 780101, 780201)
CODE_FILES = ('train_auxiliary78.py', 'auxiliary_interface78.py', 'runtime_state78.py',
              'target_preserving_crop78.py', 'stage_runtime78.py')
STOP = dict(requested=False, reason=None)


def seed_all(seed):
    random.seed(seed); np.random.seed(seed % (2**32))
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


def stopped_signal(number, frame):
    STOP.update(requested=True, reason='signal_'+str(number))


def locate(root, value):
    path = Path(value)
    return path if path.is_absolute() else root/path


def identity_key(record):
    return record['domain'], record['epoch'], record['microstep']


def read_reference(path, domain):
    records = {}
    for line in path.read_text(encoding='utf-8').splitlines():
        row = json.loads(line)
        if row['domain'] != domain:
            raise ValueError('Cross-domain input/tape reference')
        key = identity_key(row)
        if key in records:
            raise ValueError('Duplicate tape identity')
        records[key] = row
    return records


def compare_identity(actual, reference):
    for key in ('domain','epoch','microstep','optimizer_update','source_ids','input_sha256'):
        if actual[key] != reference[key]:
            raise ValueError('TRAIN replay mismatch: '+key)


def verify_inputs(spec_path, admission_path, domain, arm, stop_epoch):
    spec = json.loads(spec_path.read_text(encoding='utf-8'))
    admission = json.loads(admission_path.read_text(encoding='utf-8'))
    if admission.get('status') != 'gpu_preflight_and_budget_passed':
        raise ValueError('No actual GPU functional/resource admission')
    if admission['input_spec_sha256'] != file_sha(spec_path):
        raise ValueError('Input spec changed after admission')
    scope = dict(domain=domain, arm=arm, stop_epoch=stop_epoch)
    if scope not in admission['allowed_phases']:
        raise ValueError('Phase not admitted')
    deadline, cutoff = float(admission['deadline']), float(admission['compute_cutoff'])
    if not all(math.isfinite(x) for x in (deadline,cutoff)) or not time.time() < cutoff < deadline:
        raise ValueError('Expired/invalid resource deadline')
    if admission['resource_stage'] == 'pilot':
        if deadline-float(admission['first_gpu_started_at']) > 7200 or deadline-cutoff < 1200:
            raise ValueError('Pilot deadline/backup contract violated')
        if domain != 780001 or arm not in ('N','M') or stop_epoch not in (2,3):
            raise ValueError('Only fixed first-domain N/M pilot is admitted')
    elif admission['resource_stage'] != 'full' or stop_epoch != 10:
        raise ValueError('Unknown resource stage')
    code = {name:file_sha(Path(__file__).parent/name) for name in CODE_FILES}
    if code != admission['execution_sources_sha256']:
        raise ValueError('Execution code changed after review/resource gate')
    required = {'config','init','spm','clip_bpe','train_manifest','train_annotations',
                'val_annotations','train_image_manifest','proposal'}
    if not required <= set(spec['files']):
        raise ValueError('Missing source inputs')
    paths, digests = {}, {}
    for name, info in spec['files'].items():
        path = locate(spec_path.parent, info['path'])
        if path.stat().st_size != info['bytes'] or file_sha(path) != info['sha256']:
            raise ValueError('Asset mismatch: '+name)
        paths[name] = path
        digests[name] = dict(sha256=info['sha256'], bytes=info['bytes'])
    if digests['init']['sha256'] != INIT_SHA or digests['train_manifest']['sha256'] != TRAIN_MANIFEST_SHA:
        raise ValueError('Not the fixed public init/original20% selection')
    source = locate(spec_path.parent, spec['runtime'])
    patch = json.loads((source/'runtime78_patch.json').read_text(encoding='utf-8'))
    current = {p.relative_to(source).as_posix():file_sha(p) for p in source.rglob('*.py')}
    if current != patch['copied_python_sha256']:
        raise ValueError('Staged runtime changed')
    common = dict(version='oneref78/v1', domain=domain, files=digests, code=code,
                  runtime_python_sha256=current,
                  environment=dict(torch=torch.__version__, numpy=np.__version__,
                      cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(),
                      cudnn_benchmark=torch.backends.cudnn.benchmark,
                      cudnn_deterministic=torch.backends.cudnn.deterministic,
                      cudnn_tf32=torch.backends.cudnn.allow_tf32,
                      matmul_tf32=torch.backends.cuda.matmul.allow_tf32),
                  epochs=10, warmup_epochs=2, queries=24125, images=3399,
                  effective_batch=32, workers=2,
                  crop_contract='O:native;N/M/P/S/W:full_center_bounds78')
    return spec, paths, source, common, cutoff, deadline


def build_runtime(spec_path, spec, paths, source, domain, arm):
    seed_all(stream_seed(domain,'initialization',0))
    sys.path.insert(0,str(source))
    loader_spec = importlib.util.spec_from_file_location('native_eval78',source/'eval.py')
    ev = importlib.util.module_from_spec(loader_spec); loader_spec.loader.exec_module(ev)
    from timm.models import create_model
    from datasets import build_dataset
    import datasets.transforms as native_transforms
    from utils.misc import collate_fn, mdetr_interpolate
    from utils.loss_utils import one_ref_loss, sigmoid_focal_loss, dice_loss
    from models.utils import load_model_and_may_interpolate
    args = ev.get_args_parser().parse_args(['--task','grounding'])
    for name,value in json.loads(paths['config'].read_text(encoding='utf-8')).items():
        if hasattr(args,name): setattr(args,name,value)
    args.data_root = str(locate(spec_path.parent,spec['data_root']))
    args.split_root = str(locate(spec_path.parent,spec['split_root']))
    args.sentencepiece_model = str(paths['spm'])
    args.frozen_backbone = False; args.enable_ref_mim = False; args.enable_ref_mlm = False
    args.distributed = False; args.world_size = 1; args.seed = domain
    if args.dataset != 'unc+' or args.imsize != 384 or args.model != 'beit3_base_patch16_384':
        raise ValueError('Unexpected native model/dataset configuration')
    if args.use_mask_loss or args.use_contrastive_loss or args.enable_dynamic_mim:
        raise ValueError('Unexpected extra loss enabled')
    if not args.use_regress_box or args.drop_path != .1:
        raise ValueError('Native regression/drop-path contract changed')
    if not (args.aug_crop and args.aug_scale and args.aug_translate) or args.aug_blur:
        raise ValueError('Unexpected augmentation configuration')
    for split in ['train','val']:
        if (Path(args.split_root)/args.dataset/(args.dataset+'_'+split+'.pth')).resolve() != paths[split+'_annotations'].resolve():
            raise ValueError('Dataset loader would read a different annotation file')
    if arm != 'O':
        native_crop = native_transforms.crop
        native_transforms.RandomSizeCrop = lambda lo,hi: TargetPreservingRandomSizeCrop(lo,hi,native_crop)
    model = create_model(args.model+'_grounding',sys_args=args,pretrained=False,
                         drop_path_rate=args.drop_path,vocab_size=args.vocab_size,
                         checkpoint_activations=args.checkpoint_activations)
    raw = torch.load(paths['init'],map_location='cpu',weights_only=False)['model']
    if not {k for k in model.state_dict() if k.startswith('beit3.')} <= set(raw):
        raise ValueError('Missing pretrained backbone keys')
    load_model_and_may_interpolate(str(paths['init']),model,args.model_key,args.model_prefix)
    for name,value in raw.items():
        if name in model.state_dict() and name != 'beit3.encoder.embed_positions.A.weight':
            if not torch.equal(value,model.state_dict()[name]):
                raise ValueError('Public initialization mismatch: '+name)
    del raw
    initial_backbone_sha = json_sha({k:tensor_sha(v) for k,v in model.beit3.state_dict().items()})
    model.auxiliary78 = AuxiliaryInterface78(arm)
    manifest = json.loads(paths['train_manifest'].read_text(encoding='utf-8'))
    train = build_dataset('train',args)
    selected = []
    for row in manifest:
        value = train.images[row['source_index']]
        if value[0] != row['image'] or value[3] != row['phrase']:
            raise ValueError('Train annotation lineage mismatch')
        selected.append(value)
    train.images = selected
    if len(train) != 24125 or len({r[0] for r in selected}) != 3399:
        raise ValueError('Wrong source exposure')
    image_pins = json.loads(paths['train_image_manifest'].read_text(encoding='utf-8'))
    if set(image_pins) != {r[0] for r in selected}:
        raise ValueError('Train image manifest is not the canonical3399 set')
    folder = Path(args.data_root)/'other/images/mscoco/images/train2014'
    for name,digest in image_pins.items():
        if file_sha(folder/name) != digest:
            raise ValueError('Recovered train image mismatch: '+name)
    model.cuda()
    return dict(model=model,args=args,train=train,manifest=manifest,collate_fn=collate_fn,
                interpolate=mdetr_interpolate,one_ref_loss=one_ref_loss,
                focal=sigmoid_focal_loss,dice=dice_loss,initial_backbone_sha=initial_backbone_sha)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input-spec',type=Path,required=True)
    parser.add_argument('--execution-admission',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--domain',type=int,choices=DOMAINS,required=True)
    parser.add_argument('--arm',choices=ARMS,required=True)
    parser.add_argument('--stop-epoch',type=int,choices=(2,3,10),required=True)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--resume',type=Path)
    modes.add_argument('--branch',type=Path)
    parser.add_argument('--reference-inputs',type=Path)
    parser.add_argument('--tape',type=Path)
    cli = parser.parse_args()
    invocation_started_wall,invocation_started_mono = time.time(),time.monotonic()
    invocation_id = str(time.time_ns())
    if not torch.cuda.is_available(): raise RuntimeError('Actual CUDA runtime required')
    spec,paths,source,common,cutoff,deadline = verify_inputs(
        cli.input_spec,cli.execution_admission,cli.domain,cli.arm,cli.stop_epoch)
    if not cli.resume and not cli.branch and not (cli.arm == 'N' and cli.stop_epoch == 2 or cli.arm == 'O' and cli.stop_epoch == 10):
        raise ValueError('Clean arms must branch from the actual common warmup')
    if cli.arm in ('M','P','S','W') and cli.reference_inputs is None:
        raise ValueError('Matched N actual-input journal required')
    if cli.arm == 'W' and cli.tape is None: raise ValueError('M TRAIN scalar tape required')
    if cli.resume and cli.resume.resolve().parent != cli.out.resolve():
        raise ValueError('Resume must use own output checkpoint; branch is explicit')
    cli.out.mkdir(parents=True,exist_ok=bool(cli.resume))
    signal.signal(signal.SIGTERM,stopped_signal); signal.signal(signal.SIGINT,stopped_signal)
    torch.set_num_threads(2)
    common_sha = json_sha(common)
    protocol = dict(common_sha256=common_sha,arm=cli.arm,domain=cli.domain,
                    crop_family='original' if cli.arm == 'O' else 'target_preserving')
    if cli.arm == 'W': protocol['fixed_M_tape_sha256'] = file_sha(cli.tape)
    atomic_json(cli.out/'protocol.json',dict(common=common,**protocol))
    atomic_json(cli.out/'rng_protocol78.json',dict(
        initialization=seed_provenance(cli.domain,'initialization',0),
        epochs={str(e+1):{name:seed_provenance(cli.domain,name,e)
            for name in ['model_train','sampler','worker_augmentation']} for e in range(10)},
        usage=dict(initialization='seed_all before initialization',
            model_train='seed_all at epoch start; checkpoint RNG restored only mid-epoch',
            sampler='Python random.Random only',
            worker_augmentation='explicit Torch DataLoader generator; framework worker bootstrap')))
    runtime = build_runtime(cli.input_spec,spec,paths,source,cli.domain,cli.arm)
    model,args,train = runtime['model'],runtime['args'],runtime['train']
    interface = model.auxiliary78
    state = torch.load(cli.resume or cli.branch,map_location='cpu',weights_only=False) if cli.resume or cli.branch else None
    if state:
        if state['protocol']['common_sha256'] != common_sha:
            raise ValueError('Checkpoint common contract mismatch')
        if cli.branch:
            if state['protocol']['arm'] != 'N' or state['epoch_index'] != 2 or state['next_microstep'] != 0:
                raise ValueError('Branch requires completed clean epoch2 checkpoint')
            if [h['epoch'] for h in state['history']] != [1,2] or any(
                    h['queries'] != 24125 or h['updates'] != 754 for h in state['history']):
                raise ValueError('Shared checkpoint lacks the actual two warmup epochs')
            if cli.arm == 'O': raise ValueError('Original-crop O cannot share clean warmup')
            missing,unexpected = model.load_state_dict(state['model'],strict=False)
            allowed = {'auxiliary78.'+n for n,_ in interface.named_parameters()}
            if set(missing) != allowed or unexpected:
                raise ValueError('Warmup branch changed native parameters')
            if any(bool(p.detach()!=0) for p in interface.parameters()):
                raise ValueError('New scalar was not initialized identically')
        else:
            if state['protocol'] != protocol: raise ValueError('Cross-arm resume')
            model.load_state_dict(state['model'],strict=True)
        del state['model']
    history = list(state['history']) if state else []
    start_epoch = state['epoch_index'] if state else 0
    consumed = state['next_microstep'] if state else 0
    if start_epoch >= cli.stop_epoch: raise ValueError('Requested phase is already trained')
    trace_count = state['trace_records'] if cli.resume else 0
    update_count = state['update_records'] if cli.resume else 0
    forward_count = state['forward_records'] if cli.resume else 0
    traces,orphan_t = reconcile_journal(cli.out/'train_trace.jsonl',trace_count)
    past_traces = {identity_key(row):row for row in traces}
    if len(past_traces) != len(traces): raise ValueError('Duplicate checkpoint trace identity')
    _,orphan_u = reconcile_journal(cli.out/'updates.jsonl',update_count)
    _,orphan_f = reconcile_journal(cli.out/'forwards.jsonl',forward_count)
    if cli.resume:
        append_jsonl(cli.out/'resume_events.jsonl',dict(checkpoint_sha256=file_sha(cli.resume),
            discarded_logged_update_lower_bound=orphan_u['valid_json_records'],
            orphan_update_journal=orphan_u,orphan_trace_journal=orphan_t,
            orphan_forward_journal=orphan_f,possible_unlogged_or_partial_update_after_abrupt_failure=1,
            loader_replay_microbatches=consumed))
    reference = read_reference(cli.reference_inputs,cli.domain) if cli.reference_inputs else None
    tape = read_reference(cli.tape,cli.domain) if cli.tape else None
    if reference is not None:
        for row in traces:
            compare_identity(row,reference[identity_key(row)])
    invocation_record = dict(status='running',invocation_id=invocation_id,
        started_wall=invocation_started_wall,recorded_wall=time.time(),stop_epoch=cli.stop_epoch,
        input_spec_sha256=file_sha(cli.input_spec),admission_sha256=file_sha(cli.execution_admission),
        branch_sha256=file_sha(cli.branch) if cli.branch else None,
        reference_sha256=file_sha(cli.reference_inputs) if cli.reference_inputs else None,
        tape_sha256=file_sha(cli.tape) if cli.tape else None,deadline=deadline)
    atomic_json(cli.out/'invocation.json',invocation_record)
    append_jsonl(cli.out/'invocations.jsonl',invocation_record)
    initial_sha = state['initial_backbone_sha'] if state else runtime['initial_backbone_sha']
    optimizer = None

    def save(epoch_index,next_step,updates_in_epoch):
        interface.validate_scalars()
        value = dict(protocol=protocol,model=model.state_dict(),optimizer=optimizer.state_dict(),
            optimizer_stage='frozen' if epoch < 2 else 'full',epoch_index=epoch_index,
            next_microstep=next_step,updates_in_epoch=updates_in_epoch,history=history,
            rng=rng_snapshot(),trace_records=trace_count,update_records=update_count,
            forward_records=forward_count,initial_backbone_sha=initial_sha,
            epoch_elapsed_seconds=elapsed_base+time.monotonic()-started if next_step else 0.)
        atomic_checkpoint(cli.out/'latest.pth',value)
        if epoch_index == 2 and next_step == 0 and cli.arm == 'N' and epoch == 1:
            atomic_checkpoint(cli.out/'shared_epoch2.pth',value)

    try:
        for epoch in range(start_epoch,cli.stop_epoch):
            frozen = epoch < 2
            model.beit3.requires_grad_(not frozen); interface.set_full_stage(not frozen)
            args.use_box_mask_constraints = not frozen
            if optimizer is None or epoch == 2:
                optimizer = torch.optim.AdamW(optimizer_groups(model,interface,stage_base_lr(epoch)))
                if cli.resume and epoch == start_epoch and state['optimizer_stage'] == ('frozen' if frozen else 'full'):
                    optimizer.load_state_dict(state['optimizer'])
                if state and 'optimizer' in state: del state['optimizer']
            update_base_lr(optimizer,stage_base_lr(epoch))
            micro,acc = (8,4) if frozen else (16,2)
            seed_all(stream_seed(cli.domain,'model_train',epoch))
            order = list(range(len(train)))
            random.Random(stream_seed(cli.domain,'sampler',epoch)).shuffle(order)
            atomic_json(cli.out/f'epoch_{epoch+1}_order.json',order)
            if reference is not None:
                for step in range(1,math.ceil(len(train)/micro)+1):
                    key = (cli.domain,epoch+1,step)
                    if key not in reference or tape is not None and key not in tape:
                        raise ValueError('Incomplete matching-input/scalar reference before epoch')
            loader = DataLoader(train,batch_size=micro,sampler=order,num_workers=2,
                collate_fn=runtime['collate_fn'],persistent_workers=False,prefetch_factor=2,
                generator=torch.Generator().manual_seed(stream_seed(cli.domain,'worker_augmentation',epoch)))
            model.train(); optimizer.zero_grad(set_to_none=True)
            skip = consumed if epoch == start_epoch else 0
            updates = state['updates_in_epoch'] if cli.resume and epoch == start_epoch else 0
            seen = min(skip*micro,len(train)); started = time.monotonic()
            elapsed_base = state.get('epoch_elapsed_seconds',0.) if cli.resume and epoch == start_epoch and skip else 0.
            if not skip: save(epoch,0,0)
            iterator=iter(loader)
            atomic_json(cli.out/f'workers_epoch{epoch+1}_{invocation_id}.json',dict(
                generator=seed_provenance(cli.domain,'worker_augmentation',epoch),
                observed_iterator_base_seed=getattr(iterator,'_base_seed',None),workers=2,
                note='Native framework child seeding; child RNG states not independently observed'))
            for step,batch in enumerate(iterator,1):
                image,texts,gt,mask = batch[:4]
                if not bool(torch.isfinite(gt).all()) or cli.arm != 'O' and not bool((gt[:,2:] > 0).all()):
                    raise ValueError('Invalid transformed GT; no filtering/relabeling')
                digest = input_digest(image,texts,gt,mask)
                ids = [runtime['manifest'][i]['source_index'] for i in order[(step-1)*micro:(step-1)*micro+len(gt)]]
                identity = dict(domain=cli.domain,epoch=epoch+1,microstep=step,
                                optimizer_update=(step-1)//acc+1,source_ids=ids,input_sha256=digest)
                if step <= skip:
                    if identity_key(identity) not in past_traces:
                        raise ValueError('Missing durable replay identity')
                    compare_identity(identity,past_traces[identity_key(identity)]); continue
                if skip > 0 and step == skip+1 and cli.resume and epoch == start_epoch:
                    restore_rng(state['rng'])
                if (step-1)%acc == 0 and (STOP['requested'] or time.time() >= cutoff):
                    STOP.update(requested=True,reason=STOP['reason'] or 'compute_cutoff')
                    save(epoch,step-1,updates); break
                if reference is not None: compare_identity(identity,reference[identity_key(identity)])
                record = dict(identity,arm=cli.arm,forward_dtype='bfloat16',loss_dtype='float32',
                              log_scale=float(interface.log_scale) if interface.log_scale is not None else None,
                              scale=float(interface.positive_scale()) if interface.log_scale is not None else 1.,
                              bias=float(interface.bias) if interface.bias is not None else 0.,
                              zero_area_GT_queries=int((gt[:,2:] <= 0).any(-1).sum()))
                if cli.arm == 'W' and not frozen:
                    taped=tape[identity_key(identity)]; compare_identity(identity,taped)
                    if taped['arm'] != 'M' or taped['loss_dtype'] != 'float32':
                        raise ValueError('Not the required pre-update M TRAIN tape')
                    record.update(tape_scale=taped['scale'],tape_bias=taped['bias'])
                append_jsonl(cli.out/'train_trace.jsonl',record); trace_count += 1
                image=image.to('cuda'); gt=gt.cuda(); mask=mask.cuda()
                with torch.cuda.amp.autocast(dtype=torch.bfloat16):
                    outputs=model(image.tensors,image.mask,texts,training=True,
                        enable_ref_mim=False,enable_ref_mlm=False,global_step=epoch*len(loader)+step)
                append_jsonl(cli.out/'forwards.jsonl',dict(identity,queries=len(gt)))
                forward_count += 1
                pred,contrast,scores,seg=outputs[:4]
                parts=runtime['one_ref_loss'](args,pred.float(),gt,mask,contrast,
                    visu_sim=interface.mask_logits(scores),seg_mask=seg)
                diagnostics = None
                if cli.arm == 'W' and not frozen:
                    y=(runtime['interpolate'](mask.float(),(24,24),mode='nearest')[:,0]>.5).flatten(1).float()
                    weight,diagnostics=score_norm_weight(scores,y,record['tape_scale'],record['tape_bias'],
                        runtime['focal'],runtime['dice'])
                    for name in ('loss_mrm_focal','loss_mrm_dice'): parts[name]=parts[name]*weight
                loss=sum(v for k,v in parts.items() if k.startswith('loss_'))
                if not bool(torch.isfinite(loss)): raise FloatingPointError('Nonfinite training loss')
                (loss*effective_batch_factor(step,micro,acc,len(train),len(gt))).backward()
                seen += len(gt)
                if step%acc == 0 or step == len(loader):
                    optimizer.step(); optimizer.zero_grad(set_to_none=True); updates += 1
                    append_jsonl(cli.out/'updates.jsonl',dict(domain=cli.domain,epoch=epoch+1,
                        microstep=step,update=updates,loss=float(loss),W_diagnostics=diagnostics,
                        scalar_post_update={n:str(float(p.detach())) for n,p in interface.named_parameters()}))
                    update_count += 1
                    # Count the physical update first, then fail before any invalid
                    # state can replace a valid checkpoint or phase completion.
                    interface.validate_scalars()
                    if time.time() >= cutoff: STOP.update(requested=True,reason='compute_cutoff')
                    if step < len(loader) and (updates%128 == 0 or STOP['requested']):
                        save(epoch,step,updates)
                        atomic_json(cli.out/'progress.json',dict(status='training',epoch=epoch+1,
                            microstep=step,updates_in_epoch=updates,retained_logical_updates=sum(h['updates'] for h in history)+updates))
                        if STOP['requested']: break
                if step in (1,8,len(loader)) or step%256 == 0:
                    print('TRAIN78',json.dumps(dict(arm=cli.arm,epoch=epoch+1,microstep=step,
                        updates=updates,queries_seen=seen,loss=float(loss))),flush=True)
            if STOP['requested'] and seen < len(train): break
            if seen != len(train) or updates != 754: raise AssertionError('Incomplete retained epoch')
            if epoch == 1:
                actual=json_sha({k:tensor_sha(v) for k,v in model.beit3.state_dict().items()})
                if actual != initial_sha: raise AssertionError('Frozen backbone changed')
            history.append(dict(epoch=epoch+1,queries=seen,updates=updates,
                                retained_epoch_seconds=elapsed_base+time.monotonic()-started))
            save(epoch+1,0,0); consumed=0
            if STOP['requested']: break
        completed = bool(history) and history[-1]['epoch'] == cli.stop_epoch
        status='phase_trained_not_evaluated' if completed else 'stopped_checkpointed'
        atomic_json(cli.out/'status.json',dict(status=status,history=history,reason=STOP['reason'],
            checkpoint_sha256=file_sha(cli.out/'latest.pth'),no_dev_or_test_metrics=True))
        append_jsonl(cli.out/'invocations.jsonl',dict(status=status,invocation_id=invocation_id,
            ended_wall=time.time(),elapsed_seconds=time.monotonic()-invocation_started_mono,
            trace_records=trace_count,update_records=update_count,forward_records=forward_count,
            scope='Physical invocation time includes setup/checkpoint I/O; shared logical history is not added again'))
    except Exception as error:
        atomic_json(cli.out/'status.json',dict(status='failed_retained_checkpoint_preserved',
            error=repr(error),history=history,no_dev_or_test_metrics=True,
            actual_work_after_last_checkpoint_may_exist=True))
        append_jsonl(cli.out/'invocations.jsonl',dict(status='failed',invocation_id=invocation_id,
            ended_wall=time.time(),elapsed_seconds=time.monotonic()-invocation_started_mono,error=repr(error)))
        raise


if __name__ == '__main__':
    main()
