"""Recompute the fixed N/M development screen; never certifies a paper claim."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from runtime_state78 import atomic_json, file_sha
from evaluate_auxiliary78 import raw_native_target


def independent_iou(pred,target):
    p=pred.detach().cpu().numpy().astype(np.float64)
    t=target.detach().cpu().numpy().astype(np.float64)
    a=np.concatenate((p[:,:2]-p[:,2:]/2,p[:,:2]+p[:,2:]/2),-1).clip(0,1)
    b=np.concatenate((t[:,:2]-t[:,2:]/2,t[:,:2]+t[:,2:]/2),-1)
    inter=np.maximum(0,np.minimum(a[:,2:],b[:,2:])-np.maximum(a[:,:2],b[:,:2])).prod(-1)
    union=(a[:,2:]-a[:,:2]).prod(-1)+(b[:,2:]-b[:,:2]).prod(-1)-inter
    return inter/(union+1e-16)


def analyze(native_dir,method_dir,locks_path,out,val_annotations,canonical_pins):
    if out.exists():raise FileExistsError('Fixed pilot decision already exists')
    locks=json.loads(locks_path.read_text(encoding='utf-8'))
    rows=locks['checkpoints']
    if locks['status'] != 'all_required_checkpoints_locked_before_evaluation' or locks['phase'] != 'pilot':
        raise ValueError('Not the locked pilot panel')
    if len(rows) != 2 or {(r['domain'],r['arm'],r['epoch']) for r in rows} != {(780001,'N',3),(780001,'M',3)}:
        raise ValueError('Wrong fixed panel')
    pins=json.loads(canonical_pins.read_text(encoding='utf-8'))['inputs']
    if file_sha(val_annotations) != pins['val_annotations']['sha256']:
        raise ValueError('Not the original canonical validation annotation bytes')
    original=torch.load(val_annotations,map_location='cpu',weights_only=False)[:2048]
    expected_target=torch.stack([raw_native_target(row) for row in original])
    contracts={};data={};metrics={};errors={};manifests={}
    for arm,folder in [('N',native_dir),('M',method_dir)]:
        c=json.loads((folder/'evaluation_contract.json').read_text(encoding='utf-8'))
        r=json.loads((folder/'results.json').read_text(encoding='utf-8'))
        if c['arm'] != arm or c['domain'] != 780001 or c['epoch'] != 3 or c['split'] != 'val' or c['queries'] != 2048:
            raise ValueError('Not the fixed first-domain epoch3 dev2048 evaluation')
        expected=next(row for row in rows if row['arm']==arm)
        if c['lock_sha256'] != file_sha(locks_path) or c['checkpoint_sha256'] != expected['sha256']:
            raise ValueError('Evaluator used another lock/model')
        if r['status'] != 'completed' or r['queries'] != 2048 or r['scope'] != 'dev2048_not_full_val':
            raise ValueError('Incomplete or different evaluation scope')
        if r['checkpoint_sha256'] != c['checkpoint_sha256']:
            raise ValueError('Result/contract checkpoint mismatch')
        d=torch.load(folder/'predictions.pt',map_location='cpu',weights_only=False)
        if d['pred'].shape != (2048,4) or d['target'].shape != (2048,4) or d['iou'].shape != (2048,):
            raise ValueError('Raw predictions/true-target shapes differ')
        if not all(bool(torch.isfinite(d[k]).all()) for k in ['pred','target','iou']):
            raise ValueError('Nonfinite raw result')
        iou=d['iou'].double().numpy()
        independently=independent_iou(d['pred'],d['target'])
        errors[arm]=float(np.max(np.abs(independently-iou)))
        if errors[arm] > 1e-5 or not np.array_equal(independently>=.5,iou>=.5) or not np.array_equal(independently>=.75,iou>=.75):
            raise ValueError('Independent IoU/threshold discrepancy; no silent metric change')
        metrics[arm]=dict(acc50=100*np.mean(iou>=.5),acc75=100*np.mean(iou>=.75),box_miou=100*np.mean(iou))
        if any(abs(metrics[arm][k]-r['metrics'][k])>1e-6 for k in metrics[arm]):
            raise ValueError('Published metrics differ from raw native IoUs')
        if int((iou>=.5).sum()) != r['correct_count']:raise ValueError('Incorrect native count')
        contracts[arm]=c;data[arm]=d
        manifests[arm]=json.loads((folder/'manifest.json').read_text(encoding='utf-8'))
    if manifests['N'] != manifests['M'] or len(manifests['N']) != 2048:
        raise ValueError('N/M query ordering or raw annotation lineage differs')
    if not torch.equal(data['N']['target'],data['M']['target']):raise ValueError('N/M target mismatch')
    for i,row in enumerate(manifests['N']):
        raw=original[i]
        if row['source_index'] != i or row['image'] != raw[0] or row['original_size'] != raw[1] or row['phrase'] != raw[3] or row['raw_xywh'] != list(map(float,raw[2])):
            raise ValueError('Manifest differs from canonical original annotation')
    raw_gt_error=float((data['N']['target']-expected_target).abs().max())
    if raw_gt_error > 1e-6:raise ValueError('Actual GT differs from original source geometry')
    delta={k:metrics['M'][k]-metrics['N'][k] for k in metrics['N']}
    gate=bool(delta['acc50']>0 and delta['acc75']>=0 and delta['box_miou']>=0)
    n,m=data['N']['iou']>=.5,data['M']['iou']>=.5
    result=dict(status='completed_fixed_pilot_resource_screen',resource_gate_passed=gate,
        domain=780001,epoch=3,queries=2048,scope='historically_explored_dev2048_single_prefix_not_full_val',
        metrics=metrics,M_minus_N_percentage_points=delta,repairs=int((~n&m).sum()),regressions=int((n&~m).sum()),
        independent_iou_max_error=errors,scientific_claim_supported=False,training_stability_established=False,
        full_budget_admission=False,
        route='eligible_for_full_validation_pending_integrity_review_and_resource_plan' if gate else 'close_fixed78_pilot_no_retuning',
        explanation='One fixed point-direction resource gate only, not significance, novelty, stable efficacy '
                    'or a replacement for P/S/W/O full-budget controls and official/paper comparisons.',
        artifact_sha256={str(p):file_sha(p) for folder in [native_dir,method_dir]
            for p in [folder/'evaluation_contract.json',folder/'results.json',folder/'manifest.json',folder/'predictions.pt']},
        lock_sha256=file_sha(locks_path),analysis_source_sha256=file_sha(Path(__file__)),
        original_annotation_sha256=file_sha(val_annotations),max_original_GT_geometry_error=raw_gt_error)
    out.parent.mkdir(parents=True,exist_ok=True);atomic_json(out,result)
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--native',type=Path,required=True)
    parser.add_argument('--method',type=Path,required=True)
    parser.add_argument('--locks',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--val-annotations',type=Path,required=True)
    parser.add_argument('--canonical-pins',type=Path,required=True)
    args=parser.parse_args()
    result=analyze(args.native,args.method,args.locks,args.out,args.val_annotations,args.canonical_pins)
    print(json.dumps(dict(route=result['route'],M_minus_N=result['M_minus_N_percentage_points'])))
