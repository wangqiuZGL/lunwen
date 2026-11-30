"""CPU regression checks against the frozen deployment implementation."""
import argparse
import importlib.util
import json

import torch

from cross_view_eval_rules import derive_variants


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--deployment', required=True)
    a = p.parse_args()
    torch.set_num_threads(4)
    spec = importlib.util.spec_from_file_location('frozen_refinement', a.deployment)
    refinement = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(refinement)
    generator = torch.Generator().manual_seed(20261130)
    n = 64
    base = torch.rand(n, 4, generator=generator)
    flipped = torch.rand(n, 4, generator=generator)
    base[0] = torch.tensor([.1, .1, .0001, .0001])
    flipped[0] = torch.tensor([.9, .9, .0001, .0001])
    flipped[1] = base[1]
    maps = torch.rand(n, 2, 576, generator=generator)*2-1
    mask = torch.ones(n, 384, 384, dtype=torch.bool)
    mask[:32, 64:320, :] = False
    mask[32:, :, 32:352] = False
    texts = ['left object' if i%5 == 0 else 'object' for i in range(n)]
    derived = derive_variants(base, flipped, maps, mask, texts, refinement)
    deployed = refinement.choose_verified_box(base, flipped, maps, mask, texts)
    error = float((derived['pred']['both_maps_clipped']-deployed).abs().max())
    assert error < 1e-6, error
    assert all(torch.isfinite(v).all() for v in derived['pred'].values())
    skipped = derived['skip']
    for name in ('original_map_clipped', 'flipped_map_clipped', 'both_maps_clipped'):
        assert torch.equal(derived['pred'][name][skipped], derived['pred']['original_clipped'][skipped])
    assert torch.allclose(derived['pred']['both_maps'][1], base[1])
    # Different policy choices for genuinely conflicting candidates.
    base2 = torch.tensor([[.2, .5, .2, .2]])
    flip2 = torch.tensor([[.8, .5, .2, .2]])
    values = torch.zeros(1, 2, 576).reshape(1, 2, 24, 24)
    values[:, 0, :, 17:22] = .5
    values[:, 1, :, 2:7] = .5
    result = derive_variants(base2, flip2, values.flatten(2),
                             torch.zeros(1, 384, 384, dtype=torch.bool), ['object'], refinement)
    assert torch.equal(result['pred']['original_map'], flip2)
    assert torch.equal(result['pred']['both_maps'], base2)
    # Completely invalid images must not silently produce boxes/scores.
    try:
        derive_variants(base2, flip2, values.flatten(2),
                        torch.ones(1, 384, 384, dtype=torch.bool), ['object'], refinement)
    except ValueError:
        pass
    else:
        raise AssertionError('Expected failure on fully padded image')
    print(json.dumps(dict(status='passed', device='cpu', deployment_parity_max_error=error,
        checks=['64 randomized deployment parity cases', 'direction fallback',
                'identical-box consensus', 'empty-region nearest-valid fallback',
                'single-map vs dual-map conflict', 'fully padded image rejection'])))


if __name__ == '__main__':
    main()
