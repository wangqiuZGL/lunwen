"""Fixed comparisons of full-val final checkpoints; CPU, no test access."""
import argparse
import json
from pathlib import Path

import torch

from paired_image_statistics import cluster_bootstrap
from run_spatial_readout_probe import iou_giou


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--folder', type=Path, required=True)
    a = p.parse_args()
    torch.set_num_threads(4)
    report = json.loads((a.folder/'results.json').read_text(encoding='utf-8'))
    assert report['status'] == 'completed'
    names = ['original', 'long_native21_seed42', 'long_anchored_quality21_seed42']
    caches = {n:torch.load(a.folder/(n+'_predictions.pt'), map_location='cpu', weights_only=True) for n in names}
    images = [m['image'] for m in json.loads((a.folder/'manifest.json').read_text(encoding='utf-8'))]
    assert len(images) == 10758
    for name, cache in caches.items():
        assert torch.equal(cache['target'], caches['original']['target'])
        for mode, pred in cache['pred'].items():
            assert float((iou_giou(pred, cache['target'], evaluation=True)[0]-cache['iou'][mode]).abs().max()) < 1e-6
    comparisons = [('anchor_vs_native', names[2], 'original', names[1], 'original'),
        ('native_frozen_rule_vs_native', names[1], 'both_maps_clipped', names[1], 'original'),
        ('native_rule_vs_consensus', names[1], 'both_maps_clipped', names[1], 'consensus_clipped'),
        ('native_single_vs_dual', names[1], 'original_map_clipped', names[1], 'both_maps_clipped'),
        ('native_rule_vs_old_rule', names[1], 'both_maps_clipped', names[0], 'both_maps_clipped')]
    results = {}
    for label, cn, cm, bn, bm in comparisons:
        candidate, baseline = caches[cn]['iou'][cm], caches[bn]['iou'][bm]
        corrected = int(((candidate >= .5) & (baseline < .5)).sum())
        regressed = int(((candidate < .5) & (baseline >= .5)).sum())
        results[label] = dict(candidate=cn+'/'+cm, baseline=bn+'/'+bm,
            corrected=corrected, regressed=regressed,
            acc50=cluster_bootstrap(((candidate >= .5).float()-(baseline >= .5).float()).numpy(), images),
            acc75=cluster_bootstrap(((candidate >= .75).float()-(baseline >= .75).float()).numpy(), images),
            box_miou=cluster_bootstrap((candidate-baseline).numpy(), images))
    output = dict(comparisons=results, samples=10758,
        scope='Previously explored complete val; fixed final epoch30, seed42 only; no test reads, novelty or cross-seed claims')
    (a.folder/'paired_analysis.json').write_text(json.dumps(output, indent=2), encoding='utf-8')
    print(json.dumps(output, indent=2))


if __name__ == '__main__':
    main()
