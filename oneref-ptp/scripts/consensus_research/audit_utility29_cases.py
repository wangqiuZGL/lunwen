"""Post-hoc CPU audit of fixed policy; no fitting, thresholds or test access."""
import argparse,hashlib,json
from pathlib import Path
import torch
from fit_utility29 import prepare,clip
from run_spatial_readout_probe import iou_giou

p=argparse.ArgumentParser();p.add_argument('--cache',type=Path,required=True);p.add_argument('--policies',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
torch.set_num_threads(4);d=torch.load(a.cache/'long_native21_seed42_predictions.pt',map_location='cpu',weights_only=True);manifest=json.loads((a.cache/'manifest.json').read_text());locked=json.loads(a.policies.read_text());v=prepare(d)
x=(v['x']-torch.tensor(locked['mu']))/torch.tensor(locked['sd']);z=torch.cat([torch.ones(len(x),1),x],1).double();score=z@torch.tensor(locked['models']['ridge']['weight'],dtype=torch.double);threshold=locked['policies']['ridge']['selected']['threshold'];switch=v['unresolved']&(score>threshold)
pred=torch.where(switch[:,None],v['flip'],v['base']);current=iou_giou(pred,v['gt'],evaluation=True)[0];base=iou_giou(v['base'],v['gt'],evaluation=True)[0];bi=iou_giou(clip(d['pred']['original'],d['image_bounds']),v['gt'],evaluation=True)[0];fi=iou_giou(v['flip'],v['gt'],evaluation=True)[0]
corrected=(current>=.5)&(base<.5);regressed=(current<.5)&(base>=.5);missed=v['unresolved']&~switch&(base<.5)&(fi>=.5)
assert int(corrected.sum())==38 and int(regressed.sum())==10
assert torch.allclose(current[~v['unresolved']],base[~v['unresolved']])
wrong=current<.5;oracle=torch.stack([base,bi,fi],1).max(1).values
sets=dict(corrected=corrected,regressed=regressed,missed_recoverable=missed)
rows={}
for name,mask in sets.items():
    ids=torch.where(mask)[0].tolist();ids.sort(key=lambda i:(-float(score[i]) if name=='regressed' else -float(fi[i]-base[i]),i))
    rows[name]=[dict(manifest[i],cache_index=i,original_box=d['pred']['original'][i].tolist(),flip_box=d['pred']['flip'][i].tolist(),gt_box=v['gt'][i].tolist(),image_bounds=d['image_bounds'][i].tolist(),base_iou=float(base[i]),flip_iou=float(fi[i]),current_iou=float(current[i]),utility=float(score[i]),score_advantage=d['score_advantage'][i].tolist()) for i in ids]
def distribution(mask):
    return dict(n=int(mask.sum()),flip_iou_below_point1=int((mask&(fi<.1)).sum()),
        base_iou_below_point1=int((mask&(base<.1)).sum()),
        expression_words_mean=float(torch.tensor([len(manifest[i]['phrase'].split()) for i in torch.where(mask)[0].tolist()]).float().mean()) if mask.any() else None,
        utility_mean=float(score[mask].mean()) if mask.any() else None)
report=dict(samples=len(manifest),fixed_threshold=threshold,switches=int(switch.sum()),corrected=int(corrected.sum()),regressed=int(regressed.sum()),
    wrong_after_policy=int(wrong.sum()),missed_recoverable=int(missed.sum()),
    no_correct_cached_candidate=int((wrong&(oracle<.5)).sum()),
    recoverable_outside_eligible_unresolved=int((wrong&~v['unresolved']&(oracle>=.5)).sum()),
    switched_wrong_with_original_available=int((switch&wrong&(bi>=.5)).sum()),
    unresolved_oracle_remaining_pp=float(missed.sum()/len(manifest)*100),
    geometry_strata={k:distribution(m) for k,m in sets.items()},
    provenance={str(a.policies):hashlib.sha256(a.policies.read_bytes()).hexdigest()},
    limits=['Observed GT-relative geometry is not semantic error classification.',
            'Oracle remaining gain assumes GT selection; it does not show any learnable visual signal.',
            'Val previously explored; fixed policy audited, no refit or threshold search.',
            'Direction-skipped flip boxes have already been overwritten; no raw alternate assessment.'])
a.output.mkdir(parents=True,exist_ok=True)
(a.output/'summary.json').write_text(json.dumps(report,indent=2))
for name,rs in rows.items():(a.output/(name+'.json')).write_text(json.dumps(rs,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(report,indent=2))
