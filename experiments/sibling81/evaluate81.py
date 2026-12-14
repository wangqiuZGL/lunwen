"""Full validation for the fixed combined epoch 10. Metric loop from evaluate_auxiliary78."""
from train81 import HERE, prepare, protocol, build_runtime, file_sha, atomic_json, atomic_checkpoint
import json, torch, time
from pathlib import Path
from torch.utils.data import DataLoader
from types import SimpleNamespace
def raw_native_target(row, size=384):
    width,height = row[1]['width'],row[1]['height']
    x,y,w,h = map(int,row[2])
    ratio = size/max(width,height)
    box = torch.tensor([x,y,x+w,y+h],dtype=torch.float32)*ratio
    left = round((size-round(width*ratio))/2-.1)
    top = round((size-round(height*ratio))/2-.1)
    box += box.new_tensor([left,top,left,top])
    return torch.cat(((box[:2]+box[2:])/2,box[2:]-box[:2]))/size



def evaluate():
    started=time.monotonic()
    torch.set_num_threads(2)
    root=HERE.parent
    folder=HERE/'combined_10epochs'
    inputs,_=prepare(root,HERE/'train_instance_index79.json')
    _,spec,paths,source,domain,_=inputs
    hist=json.loads((HERE/'historical_S79.json').read_text())['common']
    if file_sha(paths['eval_image_manifest'])!=hist['files']['eval_image_manifest']['sha256']:
        raise ValueError('Validation images manifest mismatch')
    cli=SimpleNamespace(split='val',epoch=10,domain=domain,arm=protocol()['arm'],out=HERE/'val_epoch10',
                        checkpoint_locks=folder/'status.json',checkpoint=folder/'latest.pth')
    status=json.loads(cli.checkpoint_locks.read_text())
    if not status['complete'] or status['smoke_only'] or status['optimizer_updates']!=7540:
        raise ValueError('Training incomplete')
    checkpoint_sha=file_sha(cli.checkpoint)
    checkpoint=torch.load(cli.checkpoint,map_location='cpu')
    if checkpoint['protocol']!=protocol() or checkpoint['history']!=status['history']:
        raise ValueError('Wrong run')
    cutoff=float('inf')
    if checkpoint['epoch_index'] != cli.epoch:
        raise ValueError('Evaluation requires complete fixed epoch')
    if [h['epoch'] for h in checkpoint['history']] != list(range(1,cli.epoch+1)) or any(
            h['queries'] != 24125 or h['updates'] != 754 for h in checkpoint['history']):
        raise ValueError('Incomplete fixed training history')
    runtime=build_runtime(inputs[0],spec,paths,source,domain,'S')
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
        training_status_sha256=file_sha(cli.checkpoint_locks),evaluator_sha256=file_sha(Path(__file__)),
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
        print('EVALUATED81',json.dumps(dict(arm=cli.arm,domain=cli.domain,split=cli.split,metrics=metrics)),flush=True)
    except Exception:
        raise

if __name__=='__main__':
    evaluate()
