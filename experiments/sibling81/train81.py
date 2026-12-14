"""Single original20% 2+8 run. Explicit actions only, no continuation path."""
import argparse
import json
import random
import sys
from pathlib import Path
import torch
from torch.utils.data import DataLoader

HERE = Path(__file__).resolve().parent
sys.path.append(str(HERE.parent / 'tools'))
from train_auxiliary78 import (build_runtime, locate, seed_all, INIT_SHA, TRAIN_MANIFEST_SHA,
                               stage_base_lr, effective_batch_factor, stream_seed,
                               optimizer_groups, update_base_lr, AuxiliaryInterface78)
from runtime_state78 import file_sha, input_digest, atomic_json, atomic_checkpoint, append_jsonl
from instance_competition79 import InstanceDataset79, Collate79
from sibling80 import transfer80, Matched80, Batch80, order80, train80

DOMAIN = 780001
INDEX_SHA = '00390205fa266736f2c60268558b1f748a9dbaae6b7b92e633fce21c24fe16de'
OPTIONS = dict(weight=.1, mode='guided')

def schedule(e):
    return dict(epoch=e+1, frozen=e<2, micro=8 if e<2 else 16,
                accumulation=4 if e<2 else 2, base_lr=stage_base_lr(e),
                box_aux=e>=2, competition_weight=0. if e<2 else OPTIONS['weight'])

def protocol():
    return dict(arm='S_sibling81', domain=DOMAIN, init_sha256=INIT_SHA,
                manifest_sha256=TRAIN_MANIFEST_SHA, index_sha256=INDEX_SHA,
                epochs=[schedule(e) for e in range(10)], effective_batch=32,
                options=OPTIONS, teacher_iou=.5, margin=.05, max_gap=.2, huber_beta=.2, minimum_mass=1.,
                workers=2, scalar_lr=.01, weight_decay=.0001, precision='bf16 forward, fp32 loss')

def configure(model, args, e):
    frozen = e < 2
    if e == 2:
        # Match historical N -> S branch without loading an unrelated warmup.
        model.auxiliary78 = AuxiliaryInterface78('S').to(model.vision_head.weight.device)
    if model.auxiliary78.arm != ('N' if frozen else 'S'):
        raise RuntimeError('Unexpected calibration stage')
    model.beit3.requires_grad_(not frozen)
    model.auxiliary78.set_full_stage(not frozen)
    args.use_box_mask_constraints = not frozen
    model.train()

def loss_parts(runtime, outputs, gt, mask, side):
    return train80(runtime['args'], outputs, gt, mask, side,
                           runtime['model'].auxiliary78, runtime['one_ref_loss'], mode=OPTIONS['mode'],weight=OPTIONS['weight'] if runtime['args'].use_box_mask_constraints else 0.)

def prepare(root, index_path):
    path = root/'inputs/input_spec.json'
    spec = json.loads(path.read_text())
    if file_sha(HERE/'historical_S79.json')!='ff9de2eb7d46c01010edc9f446199f7414df789d37b098b094c539751095971f':raise ValueError('Historical protocol mismatch')
    hist = json.loads((HERE/'historical_S79.json').read_text())['common']
    paths = {k: locate(path.parent,v['path']) for k,v in spec['files'].items()}
    for k in ['init','config','spm','clip_bpe','train_manifest','train_annotations',
              'train_image_manifest','val_annotations']:
        if file_sha(paths[k]) != hist['files'][k]['sha256']:
            raise ValueError('Historical input mismatch: '+k)
    source = locate(path.parent,spec['runtime'])
    if {p.relative_to(source).as_posix():file_sha(p) for p in source.rglob('*.py')} != hist['runtime_python_sha256']:
        raise ValueError('Historical native code changed')
    for name in ['train_auxiliary78.py','auxiliary_interface78.py','target_preserving_crop78.py','runtime_state78.py']:
        if file_sha(HERE/name) != hist['code'][name]:
            raise ValueError('Historical helper changed: '+name)
    if file_sha(index_path) != INDEX_SHA:
        raise ValueError('Wrong competition index')
    idx = json.loads(index_path.read_text(encoding='utf-8'))
    manifest = json.loads(paths['train_manifest'].read_text())
    if [r['source_index'] for r in idx['rows']] != [r['source_index'] for r in manifest]:
        raise ValueError('Selected rows differ')
    return (path,spec,paths,source,DOMAIN,'N'),idx

def run(root,index_path,out,smoke):
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError('Requires CUDA with BF16 support')
    torch.set_num_threads(2)
    if out.resolve()!=HERE/('smoke81' if smoke else 'combined_10epochs'):raise ValueError('Use isolated output directory')
    inputs,idx = prepare(root,index_path)
    runtime = build_runtime(*inputs)
    model,args = runtime['model'],runtime['args']
    warm = InstanceDataset79(runtime['train'],idx)
    full = Matched80(runtime['train'],idx)
    out.mkdir(parents=True,exist_ok=False)
    atomic_json(out/'protocol.json',dict(protocol(),smoke_only=smoke,
        driver=file_sha(Path(__file__)),adapter=file_sha(HERE/'instance_competition79.py'),sibling=file_sha(HERE/'sibling80.py')))
    history=[]
    for e in ([0,2] if smoke else range(10)):
        configure(model,args,e)
        cfg=schedule(e)
        micro,acc=cfg['micro'],cfg['accumulation']
        if not smoke:
            if e in (0,2):
                optimizer=torch.optim.AdamW(optimizer_groups(model,model.auxiliary78,cfg['base_lr']))
            update_base_lr(optimizer,cfg['base_lr'])
        seed_all(stream_seed(DOMAIN,'model_train',e))
        train=warm if e<2 else full
        order=list(range(len(train)))
        random.Random(stream_seed(DOMAIN,'sampler',e)).shuffle(order)
        if e>=2:
            train.epoch=e
            order=order80(idx,stream_seed(DOMAIN,'sampler',e))
        loader=DataLoader(train,batch_size=micro,sampler=order,num_workers=2,
            collate_fn=(Collate79 if e<2 else Batch80)(runtime['collate_fn']),persistent_workers=False,prefetch_factor=2,
            generator=torch.Generator().manual_seed(stream_seed(DOMAIN,'worker_augmentation',e)))
        model.zero_grad(set_to_none=True)
        torch.cuda.reset_peak_memory_stats()
        updates=seen=eligible=0
        for step,(batch,side) in enumerate(loader,1):
            image,text,gt,mask=batch[:4]
            if not torch.isfinite(gt).all() or not (gt[:,2:]>0).all():
                raise ValueError('Invalid augmented target')
            append_jsonl(out/'inputs.jsonl',dict(epoch=e+1,step=step,
                source_ids=[s['source_index'] for s in side],input_sha256=input_digest(image,text,gt,mask)))
            image=image.to('cuda')
            gt,mask=gt.cuda(),mask.cuda()
            with torch.cuda.amp.autocast(dtype=torch.bfloat16):
                outputs=model(image.tensors,image.mask,text,training=True,enable_ref_mim=False,
                              enable_ref_mlm=False,global_step=e*len(loader)+step)
            parts,stats=loss_parts(runtime,outputs,gt,mask,side)
            loss=sum(v for k,v in parts.items() if k.startswith('loss_'))
            if not torch.isfinite(loss):
                raise FloatingPointError('Nonfinite total loss')
            if smoke and e>=2:
                # At initialization there may be no natural teacher. Exercise the
                # extra gradient path separately without altering training inputs.
                z=outputs[2][:2].float()
                probe=z-z.detach()
                offsets=torch.zeros_like(z)
                offsets[0,0]=.15
                offsets[1,1]=.02
                w=torch.eye(2,576)
                meta=[dict(phrase80=str(j),ann_ids=[1,2],polygon=w,box=w) for j in range(2)]
                box=z.new_tensor([[.5,.5,.2,.2],[.1,.1,.2,.2]])
                extra,detail=transfer80(probe+offsets,box,box[:1].repeat(2,1),meta)
                extra.backward(retain_graph=True)
                grads=[p.grad for p in model.parameters() if p.grad is not None]
                if detail['active']!=1 or not all(torch.isfinite(g).all() for g in grads) or not any(g.abs().max()>0 for g in grads):
                    raise RuntimeError('Controlled transfer backward failed')
                stats['controlled_backward']=True
                model.zero_grad(set_to_none=True)
            (loss*effective_batch_factor(step,micro,acc,len(train),len(gt))).backward()
            seen+=len(gt)
            eligible+=stats.get('active',0)
            if step==1 or step%256==0:
                append_jsonl(out/'loss.jsonl',dict(epoch=e+1,step=step,**stats,
                    losses={k:float(v.detach()) for k,v in parts.items() if k.startswith('loss_')}))
            if smoke:
                if not all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None):
                    raise RuntimeError('GPU smoke has nonfinite gradients')
                model.zero_grad(set_to_none=True)
                break
            if step%acc==0 or step==len(loader):
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                model.auxiliary78.validate_scalars()
                updates+=1
        if not smoke and (seen!=24125 or updates!=754 or (e>=2 and not eligible)):
            raise RuntimeError('Incomplete epoch or inactive competition')
        history.append(dict(epoch=e+1,queries=seen,active=eligible,updates=updates,
                            peak_allocated=torch.cuda.max_memory_allocated()))
        if not smoke:
            atomic_checkpoint(out/'latest.pth',dict(model=model.state_dict(),optimizer=optimizer.state_dict(),
                              history=history,protocol=protocol(),epoch_index=e+1))
        atomic_json(out/'status.json',dict(history=history,smoke_only=smoke,
            complete=(e==2 if smoke else e==9),optimizer_updates=sum(h['updates'] for h in history)))

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('action',choices=['protocol','verify','smoke','train'])
    parser.add_argument('--root',type=Path,default=Path('/hy-tmp/oneref-research78'))
    parser.add_argument('--index',type=Path,default=HERE/'train_instance_index79.json')
    parser.add_argument('--out',type=Path)
    cli=parser.parse_args()
    if cli.action=='protocol':
        print(json.dumps(protocol(),indent=2))
    elif cli.action=='verify':
        _,idx=prepare(cli.root,cli.index)
        print('verified',len(idx['rows']),len(idx['objects']))
    else:
        if cli.out is None:parser.error('--out required')
        run(cli.root,cli.index,cli.out,cli.action=='smoke')
