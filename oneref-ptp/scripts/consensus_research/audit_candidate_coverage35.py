"""Post-hoc candidate availability audit; never a deployable GT selector."""
import json
from pathlib import Path
import torch
from fit_utility29 import clip
from run_spatial_readout_probe import iou_giou


def main():
    root = Path(__file__).resolve().parents[1]
    cache = root / 'oss-results/layerwise_20261127'
    out = root / 'refine-logs/proposal28/coverage35'
    out.mkdir(parents=True, exist_ok=True)
    scale = torch.load(cache / 'scale03/predictions.pt', map_location='cpu', weights_only=False)
    native = torch.load(cache / 'roi_val31/predictions.pt', map_location='cpu', weights_only=False)
    s = scale['iou']
    original = s['original'] >= .5
    scale_union = torch.stack([s[k] for k in ['original', 'scale352', 'scale320']]).amax(0)
    iou = native['iou']
    clipped_iou = [iou_giou(clip(native['pred'][k], native['image_bounds']), native['target'], evaluation=True)[0]
                   for k in ['original', 'flip']]
    pair_best = torch.stack(clipped_iou).amax(0)
    # The deployed fixed rule can return an averaged box, a third available candidate.
    available_best = torch.maximum(pair_best, iou['verified_consensus_0.02'])
    missing = pair_best < .5
    bins = [0, .1, .25, .4, .5]
    report = {
        'scope': 'Descriptive GT-based candidate oracle only. Not inference accuracy or a novelty/effect claim.',
        'old_scale256': {
            'backbone': 'original checkpoint, NOT continued native21',
            'samples': len(original),
            'original_correct': int(original.sum()),
            'three_scale_oracle_correct': int((scale_union >= .5).sum()),
            'additional_recoverable': int(((scale_union >= .5) & ~original).sum()),
            'scale352_only_rescues': int(((s['scale352'] >= .5) & ~original & (s['scale320'] < .5)).sum()),
            'scale320_only_rescues': int(((s['scale320'] >= .5) & ~original & (s['scale352'] < .5)).sum()),
            'both_scaled_rescue': int(((s['scale320'] >= .5) & (s['scale352'] >= .5) & ~original).sum()),
        },
        'native21_fullval_two_candidate': {
            'samples': len(pair_best),
            'neither_candidate_correct': int(missing.sum()),
            'two_candidate_oracle_correct': int((~missing).sum()),
            'with_fixed_rule_fused_candidate_missing': int((available_best < .5).sum()),
            'best_iou_bins': [
                {'lower': lo, 'upper_exclusive': hi,
                 'count': int(((pair_best >= lo) & (pair_best < hi)).sum())}
                for lo, hi in zip(bins[:-1], bins[1:])
            ],
        },
        'limitations': [
            'Different checkpoints/sample sets: do not combine old scale and native21 results.',
            'IoU below 0.1 does not prove an instance error; boundary and annotation ambiguity remain possible.',
            'Cached ROI vectors omit the full patch grid, so new spatial readout cannot be verified from this cache.',
            'Official validation has been used in development; no independent test claim.',
        ],
    }
    (out / 'results.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
