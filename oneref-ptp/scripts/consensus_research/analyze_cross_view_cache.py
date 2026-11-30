"""CPU-only, fixed-threshold ablations. Never loads a model or test split."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from paired_image_statistics import cluster_bootstrap
from run_spatial_readout_probe import iou_giou


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def measure(iou, reference):
    good, before = iou >= .5, reference >= .5
    return dict(acc50=float(good.float().mean()*100),
                acc75=float((iou >= .75).float().mean()*100),
                box_miou=float(iou.mean()*100),
                corrected=int((good & ~before).sum()),
                regressed=int((~good & before).sum()))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--cache', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    data = torch.load(args.cache/'predictions.pt', map_location='cpu', weights_only=True)
    manifest = json.loads((args.cache/'manifest.json').read_text(encoding='utf-8'))
    protocol = json.loads((args.cache/'results.json').read_text(encoding='utf-8'))['protocol']
    if protocol['split'] != 'val' or not protocol['full']:
        raise ValueError('This analysis is explicitly limited to the complete development val cache.')
    n = len(manifest)
    assert n == len(data['target']) == len(data['score_advantage'])
    assert torch.isfinite(data['score_advantage']).all()
    original, flipped = data['pred']['original'], data['pred']['flip']
    target = data['target']
    reference = data['iou']['original']
    errors = {}
    for name, pred in data['pred'].items():
        computed = iou_giou(pred, target, evaluation=True)[0]
        errors[name] = float((computed-data['iou'][name]).abs().max())
    assert max(errors.values()) < 1e-6, errors
    assert torch.equal(flipped[data['skip']], original[data['skip']])

    conflict = (data['agreement'] < .5) & ~data['skip']
    s = data['score_advantage']
    policies = dict(original_map=s[:, 0] > .02,
                    flipped_map=s[:, 1] > .02,
                    both_maps=(s > .02).all(-1))
    # All new ablations share the exact same unprojected boxes and direction fallback.
    # Image-content bounds were not saved; never infer them from GT or output boxes.
    candidates = dict(original=original, flip=flipped,
                      mean=data['pred']['mean'],
                      agreement_only=data['pred']['consensus_mean'])
    for name, accept in policies.items():
        chosen = torch.where((accept & ~data['skip'])[:, None], flipped, original)
        candidates[name] = torch.where((data['agreement'] >= .5)[:, None],
                                       data['pred']['mean'], chosen)
    ious = {k: iou_giou(v, target, evaluation=True)[0] for k, v in candidates.items()}
    images = [m['image'] for m in manifest]
    results = {k: measure(v, reference) for k, v in ious.items()}
    pairwise = {}
    for name, a, b in [('both_vs_agreement', 'both_maps', 'agreement_only'),
                       ('both_vs_original_map', 'both_maps', 'original_map'),
                       ('both_vs_flipped_map', 'both_maps', 'flipped_map')]:
        pairwise[name] = dict(
            acc50=cluster_bootstrap(((ious[a] >= .5).float()-(ious[b] >= .5).float()).numpy(), images),
            acc75=cluster_bootstrap(((ious[a] >= .75).float()-(ious[b] >= .75).float()).numpy(), images),
            box_miou=cluster_bootstrap((ious[a]-ious[b]).numpy(), images))
    projected_names = dict(original_clipped='valid_projection',
                           agreement_clipped='consensus_projection',
                           deployed_both_clipped='verified_consensus_0.02')
    deployed = {k: measure(data['iou'][v], reference) for k, v in projected_names.items()}
    for name, a, b in [('clipping_only', 'valid_projection', 'original'),
                       ('verification_beyond_agreement_and_clipping',
                        'verified_consensus_0.02', 'consensus_projection')]:
        pairwise[name] = dict(acc50=cluster_bootstrap(
            ((data['iou'][a] >= .5).float()-(data['iou'][b] >= .5).float()).numpy(), images),
            box_miou=cluster_bootstrap((data['iou'][a]-data['iou'][b]).numpy(), images))
    decisions = {}
    flip_iou = data['iou']['flip']
    useful = conflict & (reference < .5) & (flip_iou >= .5)
    harmful = conflict & (reference >= .5) & (flip_iou < .5)
    for name, accept in policies.items():
        selected = conflict & accept
        decisions[name] = dict(conflict_switches=int(selected.sum()),
            corrected=int((selected & useful).sum()), regressed=int((selected & harmful).sum()),
            missed_correctable=int((useful & ~selected).sum()),
            switched_both_wrong=int((selected & (reference < .5) & (flip_iou < .5)).sum()),
            switched_both_correct=int((selected & (reference >= .5) & (flip_iou >= .5)).sum()))
    groups = dict(all=torch.ones(n, dtype=torch.bool),
                  agreement=(data['agreement'] >= .5) & ~data['skip'],
                  conflict=conflict, direction_skipped=data['skip'])
    subgroup = {name: dict(samples=int(mask.sum()),
                 metrics={k: measure(v[mask], reference[mask]) for k, v in ious.items()})
                for name, mask in groups.items() if mask.any()}
    changed = conflict & (policies['original_map'] != policies['both_maps'])
    examples = [dict(manifest[i], original_iou=float(reference[i]),
                    flip_iou=float(flip_iou[i]), advantage=s[i].tolist(),
                    outcome='flip_corrects' if useful[i] else 'flip_harms' if harmful[i] else 'threshold_unchanged')
                for i in torch.where(changed)[0].tolist()]
    report = dict(samples=n, threshold=.02, iou_cache_max_errors=errors,
        provenance={name:digest(args.cache/name) for name in ['predictions.pt','manifest.json','results.json']},
        matched_unprojected=results, deployed_projected=deployed,
        pairwise_image_bootstrap=pairwise, conflict_decisions=decisions, subgroups=subgroup,
        original_map_switches_rejected_by_both=examples,
        limitations=['Repeatedly explored official val: descriptive, not independent confirmation.',
          'Fixed checkpoint only; no training-seed uncertainty.',
          'New single-map ablations omit image-content projection in EVERY compared arm; cached deployed projection shown separately.',
          'Threshold .02 unchanged; no threshold search and no test reads.',
          'GT only evaluates outcomes; never changes selection.',
          'Box IoU outcome is not an instance-identity annotation.'])
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output/'results.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    lines = ['# Cross-view cache ablation (CPU only)', '',
             'Complete development val, n=10758; fixed margin 0.02. No new training/test evaluation.', '',
             '## Matched ablations without image-content projection', '',
             '|Method|Acc50|Acc75|Box mIoU|Corrected|Regressed|',
             '|---|---:|---:|---:|---:|---:|']
    for name, r in results.items():
        lines.append(f"|{name}|{r['acc50']:.4f}|{r['acc75']:.4f}|{r['box_miou']:.4f}|{r['corrected']}|{r['regressed']}|")
    lines += ['', '## Cached deployed rules with image-content projection', '',
              '|Method|Acc50|Acc75|Box mIoU|Corrected|Regressed|',
              '|---|---:|---:|---:|---:|---:|']
    for name, r in deployed.items():
        lines.append(f"|{name}|{r['acc50']:.4f}|{r['acc75']:.4f}|{r['box_miou']:.4f}|{r['corrected']}|{r['regressed']}|")
    lines += ['', '## Decisions on conflicting non-directional samples', '',
              '|Policy|Switches|Corrected|Regressed|Missed correctable|',
              '|---|---:|---:|---:|---:|']
    for name, r in decisions.items():
        lines.append(f"|{name}|{r['conflict_switches']}|{r['corrected']}|{r['regressed']}|{r['missed_correctable']}|")
    lines += ['', '## Paired image-cluster bootstrap', '']
    for name, metrics in pairwise.items():
        for metric, r in metrics.items():
            lines.append(f"- {name}/{metric}: {r['delta_pp']:+.4f} pp, 95% CI {r['ci95_pp']}.")
    lines += ['', '## Limits', ''] + ['- '+v for v in report['limitations']]
    (args.output/'REPORT.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    print(json.dumps(dict(output=str(args.output), matched=results, conflict=decisions,
                          projected=deployed), indent=2))


if __name__ == '__main__':
    main()
