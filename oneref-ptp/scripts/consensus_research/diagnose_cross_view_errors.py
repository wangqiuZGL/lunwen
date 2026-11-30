"""Post-hoc CPU strata and training-calibration supervision-risk counts."""
import argparse
import json
from pathlib import Path

import torch


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    torch.set_num_threads(4)
    folder = a.root/'verify_full13'
    data = torch.load(folder/'predictions.pt', map_location='cpu', weights_only=True)
    manifest = json.loads((folder/'manifest.json').read_text(encoding='utf-8'))
    before = data['iou']['original']
    after = data['iou']['verified_consensus_0.02']
    words = torch.tensor([len(m['phrase'].split()) for m in manifest])
    area = data['target'][:, 2]*data['target'][:, 3]
    groups = dict(words_le3=words <= 3, words_4to8=(words > 3) & (words <= 8),
        words_gt8=words > 8, padded_area_lt_01=area < .1, padded_area_ge_01=area >= .1,
        initial_iou_lt_01=before < .1, initial_iou_01_to_05=(before >= .1) & (before < .5),
        initial_iou_05_to_075=(before >= .5) & (before < .75), initial_iou_ge_075=before >= .75)
    strata = {}
    for name, mask in groups.items():
        b, c = before[mask], after[mask]
        strata[name] = dict(samples=int(mask.sum()),
            original_acc50=float((b >= .5).float().mean()*100),
            deployed_acc50=float((c >= .5).float().mean()*100),
            corrected50=int(((b < .5) & (c >= .5)).sum()),
            regressed50=int(((b >= .5) & (c < .5)).sum()),
            corrected75=int(((b < .75) & (c >= .75)).sum()),
            regressed75=int(((b >= .75) & (c < .75)).sum()),
            box_miou_delta_pp=float((c-b).mean()*100))
    transitions = {}
    for name, left, right in [('clipping','original','valid_projection'),
            ('consensus_after_clipping','valid_projection','consensus_projection'),
            ('verification_after_consensus','consensus_projection','verified_consensus_0.02')]:
        b, c = data['iou'][left], data['iou'][right]
        transitions[name] = dict(corrected50=int(((b < .5) & (c >= .5)).sum()),
            regressed50=int(((b >= .5) & (c < .5)).sum()),
            delta_acc50_pp=float(((c >= .5).float()-(b >= .5).float()).mean()*100))
    conflict = (data['agreement'] < .5) & ~data['skip']
    opportunity = conflict & (before < .5) & (data['iou']['flip'] >= .5)
    original_support = data['score_advantage'][:, 0] > .02
    flip_support = data['score_advantage'][:, 1] > .02
    opportunity_patterns = {name:int((opportunity & mask).sum()) for name, mask in dict(
        both=original_support & flip_support,
        original_only=original_support & ~flip_support,
        flip_only=~original_support & flip_support,
        neither=~original_support & ~flip_support).items()}
    calibration = torch.load(a.root/'verify_calibration12/predictions.pt', map_location='cpu', weights_only=True)
    b, t = calibration['iou']['original'], calibration['iou']['verified_consensus_0.02']
    accepted = (t >= .5) & (t-b > .01)
    risk = dict(samples=len(b), accepted=int(accepted.sum()), fallback_anchor=int((~accepted).sum()),
        fallback_original_wrong50=int((~accepted & (b < .5)).sum()),
        accepted_teacher_below75=int((accepted & (t < .75)).sum()),
        accepted_teacher_above75=int((accepted & (t >= .75)).sum()),
        scope='Replay of the existing gate on official-train calibration512, NOT the actual training4096 teacher cache')
    result = dict(scope='Post-hoc development val strata and train calibration diagnostic; no causal attribution',
        strata=strata, stage_transitions=transitions,
        conflict_correctable=int(opportunity.sum()), opportunity_evidence_patterns=opportunity_patterns,
        calibration_anchor_risk=risk,
        limitations=['Padded box area is not object area relative to original unpadded image.',
                     'Phrase word count does not certify syntactic complexity.',
                     'Low IoU does not certify wrong instance identity.',
                     'Calibration512 is not training4096; do not extrapolate its counts.',
                     'Fallback-to-wrong-box count is a potential loss conflict, not proof of the cause of training regression.'])
    a.output.mkdir(parents=True, exist_ok=True)
    (a.output/'error_strata.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
