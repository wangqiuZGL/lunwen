"""Recompute tomorrow's report from archived predictions and a fresh head fit."""
import json
from pathlib import Path
import torch
from fit_utility29 import prepare
from paired_image_statistics import cluster_bootstrap
from run_spatial_readout_probe import iou_giou


def main():
    torch.set_num_threads(4);root=Path(__file__).resolve().parents[1]
    out=root/'refine-logs/proposal28/deadline37';cache=root/'oss-results/layerwise_20261127'
    lock=json.loads((out/'retrained/locked_policies.json').read_text())
    old=json.loads((root/'refine-logs/proposal28/utility29/locked_policies.json').read_text())
    assert lock['models']['ridge']==old['models']['ridge'] and lock['policies']['ridge']==old['policies']['ridge']
    d=torch.load(cache/'long_full_val22/long_native21_seed42_predictions.pt',map_location='cpu',weights_only=True)
    original=torch.load(cache/'verify_full13/predictions.pt',map_location='cpu',weights_only=True)
    assert torch.equal(d['target'],original['target'])
    manifest=json.loads((cache/'long_full_val22/manifest.json').read_text())
    original_manifest=json.loads((cache/'verify_full13/manifest.json').read_text())
    assert [m['source_index'] for m in manifest]==[m['source_index'] for m in original_manifest]
    v=prepare(d);x=(v['x']-torch.tensor(lock['mu']))/torch.tensor(lock['sd'])
    score=torch.cat((torch.ones(len(x),1),x),1).double()@torch.tensor(lock['models']['ridge']['weight'],dtype=torch.double)
    threshold=lock['policies']['ridge']['selected']['threshold'];switch=v['unresolved']&(score>threshold)
    pred=torch.where(switch[:,None],v['flip'],v['base'])
    arrays={'original_single':original['iou']['original'],'continued_single':d['iou']['original'],
            'continued_fixed_two_view':iou_giou(v['base'],v['gt'],evaluation=True)[0],
            'continued_ridge_two_view':iou_giou(pred,v['gt'],evaluation=True)[0]}
    rows={k:dict(acc50=float((val>=.5).float().mean()*100),acc75=float((val>=.75).float().mean()*100),box_miou=float(val.mean()*100),correct=int((val>=.5).sum())) for k,val in arrays.items()}
    comparisons={};images=[m['image'] for m in manifest]
    for lhs,rhs in [('continued_single','original_single'),('continued_ridge_two_view','continued_single'),('continued_ridge_two_view','continued_fixed_two_view')]:
        a,b=arrays[lhs],arrays[rhs];comparisons[lhs+'_vs_'+rhs]=dict(corrected=int(((a>=.5)&(b<.5)).sum()),regressed=int(((a<.5)&(b>=.5)).sum()),acc50=cluster_bootstrap(((a>=.5).float()-(b>=.5).float()).numpy(),images))
    assert rows['continued_ridge_two_view']['correct']==8291
    report=dict(samples=len(pred),rows=rows,comparisons=comparisons,head_retraining_exactly_reproduced=True,
        limitations=['One trained backbone seed, not multi-seed robustness.','Complete val has development history.','2-view versus 1-view gains include extra inference compute.','Ridge gains include extra official-train head supervision.','No new independent test evaluation in this run.'])
    (out/'comparison.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))


if __name__=='__main__':main()
