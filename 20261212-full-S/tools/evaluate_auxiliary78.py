"""Locked-checkpoint native evaluation. Never obtains GT from model outputs."""
import argparse
import json
import time
from pathlib import Path
import torch
from torch.utils.data import DataLoader
from train_auxiliary78 import verify_inputs, build_runtime, locate, DOMAINS, ARMS
from runtime_state78 import atomic_json, atomic_checkpoint, file_sha


def raw_native_target(row, size=384):
    width,height = row[1]['width'],row[1]['height']
    x,y,w,h = map(int,row[2])
    ratio = size/max(width,height)
    box = torch.tensor([x,y,x+w,y+h],dtype=torch.float32)*ratio
    left = round((size-round(width*ratio))/2-.1)
    top = round((size-round(height*ratio))/2-.1)
    box += box.new_tensor([left,top,left,top])
    return torch.cat(((box[:2]+box[2:])/2,box[2:]-box[:2]))/size


def check_locks(path, domain, arm, epoch, checkpoint):
    locks = json.loads(path.read_text(encoding='utf-8'))
    expected = {(780001,a,3) for a in ['N','M']} if epoch == 3 else {
        (d,a,10) for d in DOMAINS for a in ARMS}
    entries = locks['checkpoints']
    identities = {(r['domain'],r['arm'],r['epoch']) for r in entries}
    if len(entries) != len(expected) or identities != expected:
        raise ValueError('All predetermined checkpoints must be locked before evaluation')
    if locks['status'] != 'all_required_checkpoints_locked_before_evaluation':
        raise ValueError('Checkpoint panel is not locked')
    for row in entries:
        p = locate(path.parent,row['path'])
        if p.stat().st_size != row['bytes'] or len(row['sha256']) != 64:
            raise ValueError('Locked checkpoint panel is incomplete')
    # The controller hashes the whole panel once at locking. Each evaluator then
    # rehashes its own model; repeatedly hashing18 optimizer snapshots per split
    # would add terabytes of redundant disk I/O without evaluating more models.
    record = next(r for r in entries if (r['domain'],r['arm'],r['epoch']) == (domain,arm,epoch))
    if file_sha(checkpoint) != record['sha256']:
        raise ValueError('Not the fixed final checkpoint')
    return record['sha256']


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--input-spec',type=Path,required=True)
    parser.add_argument('--execution-admission',type=Path,required=True)
    parser.add_argument('--checkpoint-locks',type=Path,required=True)
    parser.add_argument('--checkpoint',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--domain',type=int,choices=DOMAINS,required=True)
    parser.add_argument('--arm',choices=ARMS,required=True)
    parser.add_argument('--epoch',type=int,choices=(3,10),required=True)
    parser.add_argument('--split',choices=('val','testA','testB'),required=True)
    cli=parser.parse_args()
    started=time.monotonic()
    if cli.epoch == 3 and cli.split != 'val':raise ValueError('Pilot cannot read test splits')
    spec,paths,source,common,cutoff,deadline=verify_inputs(cli.input_spec,
        cli.execution_admission,cli.domain,cli.arm,cli.epoch)
    admission=json.loads(cli.execution_admission.read_text(encoding='utf-8'))
    expected_code=admission['orchestration_sources_sha256'][Path(__file__).name]
    if file_sha(Path(__file__)) != expected_code:raise ValueError('Evaluator changed after review')
    allowed=dict(domain=cli.domain,arm=cli.arm,epoch=cli.epoch,split=cli.split)
    if allowed not in admission['allowed_evaluations']:raise ValueError('Evaluation not admitted')
    checkpoint_sha=check_locks(cli.checkpoint_locks,cli.domain,cli.arm,cli.epoch,cli.checkpoint)
    # No val/test annotation parsing happens above the completed-panel lock check.
    checkpoint=torch.load(cli.checkpoint,map_location='cpu',weights_only=False)
    from runtime_state78 import json_sha
    if checkpoint['protocol']['common_sha256'] != json_sha(common):raise ValueError('Checkpoint input contract mismatch')
    if checkpoint['protocol']['arm'] != cli.arm or checkpoint['protocol']['domain'] != cli.domain:
        raise ValueError('Checkpoint identity mismatch')
    if checkpoint['epoch_index'] != cli.epoch or checkpoint['next_microstep'] != 0:
        raise ValueError('Evaluation requires complete fixed epoch')
    if [h['epoch'] for h in checkpoint['history']] != list(range(1,cli.epoch+1)) or any(
            h['queries'] != 24125 or h['updates'] != 754 for h in checkpoint['history']):
        raise ValueError('Incomplete fixed training history')
    runtime=build_runtime(cli.input_spec,spec,paths,source,cli.domain,cli.arm)
    model,args=runtime['model'],runtime['args']
    model.load_state_dict(checkpoint['model'],strict=True)
    del checkpoint
    model.eval()
    from datasets import build_dataset
    from utils.eval_utils import trans_vg_eval_test_iou
    annotation_key=cli.split+'_annotations'
    if annotation_key not in paths or 'eval_image_manifest' not in paths:
        raise ValueError('Evaluation assets were not sealed in the initial input spec')
    actual_path=Path(args.split_root)/args.dataset/(args.dataset+'_'+cli.split+'.pth')
    if actual_path.resolve() != paths[annotation_key].resolve():raise ValueError('Wrong evaluation annotation file')
    dataset=build_dataset(cli.split,args)
    if cli.epoch == 3:dataset.images=dataset.images[:2048]
    if cli.epoch == 3 and len(dataset) != 2048:raise ValueError('Not canonical dev2048')
    if {r[0] for r in runtime['train'].images}&{r[0] for r in dataset.images}:
        raise ValueError('Train/evaluation image overlap')
    image_pins=json.loads(paths['eval_image_manifest'].read_text(encoding='utf-8'))
    folder=Path(args.data_root)/'other/images/mscoco/images/train2014'
    for name in {r[0] for r in dataset.images}:
        if name not in image_pins or file_sha(folder/name) != image_pins[name]:
            raise ValueError('Recovered evaluation image mismatch')
    cli.out.mkdir(parents=True,exist_ok=False)
    manifest=[dict(source_index=i,image=r[0],original_size=r[1],raw_xywh=list(map(float,r[2])),phrase=r[3])
              for i,r in enumerate(dataset.images)]
    atomic_json(cli.out/'manifest.json',manifest)
    atomic_json(cli.out/'evaluation_contract.json',dict(checkpoint_sha256=checkpoint_sha,
        lock_sha256=file_sha(cli.checkpoint_locks),evaluator_sha256=file_sha(Path(__file__)),
        domain=cli.domain,arm=cli.arm,epoch=cli.epoch,split=cli.split,queries=len(dataset),
        forward='native FP32 eval, learned pooling scale retained for P/S',
        scope='historically_explored_dev2048' if cli.epoch == 3 else 'full_exposed_'+cli.split,
        GT='Native dataset target checked against raw annotation geometry, never model output'))
    loader=DataLoader(dataset,batch_size=16,shuffle=False,num_workers=2,
        collate_fn=runtime['collate_fn'],generator=torch.Generator().manual_seed(780043))
    predictions=[];targets=[];ious=[];seen=0;correct_count=0;gt_error=0.
    try:
        with torch.no_grad():
            for batch in loader:
                if time.time() >= cutoff:raise TimeoutError('Evaluation compute cutoff; reserve backup')
                image,texts,gt=batch[:3]
                expected=torch.stack([raw_native_target(dataset.images[i]) for i in range(seen,seen+len(gt))])
                error=float((gt-expected).abs().max());gt_error=max(gt_error,error)
                if error > 1e-6:raise ValueError('Raw annotation/native GT geometry mismatch')
                image=image.to('cuda')
                pred=model(image.tensors,image.mask,texts)[0]
                if not bool(torch.isfinite(pred).all()):raise FloatingPointError('Nonfinite native boxes')
                correct,iou=trans_vg_eval_test_iou(pred,gt.cuda())
                predictions.append(pred.cpu());targets.append(gt);ious.append(iou.cpu())
                correct_count+=int(correct);seen+=len(gt)
        if seen != len(dataset):raise AssertionError('Incomplete evaluation')
        iou=torch.cat(ious)
        if correct_count != int((iou >= .5).sum()):raise AssertionError('Official metric count mismatch')
        metrics=dict(acc50=100*correct_count/seen,acc75=100*int((iou>=.75).sum())/seen,
                     box_miou=100*float(iou.double().mean()))
        atomic_checkpoint(cli.out/'predictions.pt',dict(pred=torch.cat(predictions),target=torch.cat(targets),iou=iou))
        atomic_json(cli.out/'results.json',dict(status='completed',metrics=metrics,
            correct_count=correct_count,queries=seen,max_raw_GT_error=gt_error,
            checkpoint_sha256=checkpoint_sha,seconds=time.monotonic()-started,
            scope='dev2048_not_full_val' if cli.epoch == 3 else 'full_'+cli.split,
            metric_implementation='Pinned original utils.eval_utils.trans_vg_eval_test_iou'))
        print('EVALUATED78',json.dumps(dict(arm=cli.arm,domain=cli.domain,split=cli.split,metrics=metrics)),flush=True)
    except Exception as error:
        if predictions:
            atomic_checkpoint(cli.out/'partial_predictions.pt',dict(pred=torch.cat(predictions),
                target=torch.cat(targets),iou=torch.cat(ious),queries=seen))
        atomic_json(cli.out/'results.json',dict(status='incomplete',queries=seen,
            expected_queries=len(dataset),error=repr(error),metrics=None))
        raise


if __name__=='__main__':main()
