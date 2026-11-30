"""Label-free fixed-rule ablations for evaluation, separate from deployment."""
import math
import re

import torch


def derive_variants(base, reflected, score_maps, padding_mask, texts, refinement):
    """Reflected boxes/maps must already be aligned to the original image."""
    n, views, patches = score_maps.shape
    side = math.isqrt(patches)
    if views != 2 or side*side != patches or len(base) != n:
        raise ValueError('Expected two aligned square score grids per image')
    if not torch.isfinite(score_maps).all():
        raise ValueError('Nonfinite score map')
    bounds = refinement.image_bounds(padding_mask)
    frame = base.new_tensor([0, 0, 1, 1]).expand(n, -1)
    valid = torch.nn.functional.adaptive_avg_pool2d(
        (~padding_mask.bool()).float()[:, None], (side, side)).flatten(1) > .5
    if not valid.any(-1).all():
        raise ValueError('No valid patch centers')
    skip = torch.tensor([bool(re.search(r'left|right|north|south|east|west|clock', t.lower()))
                         for t in texts], device=base.device)
    reflected = torch.where(skip[:, None], base, reflected)
    axis = (torch.arange(side, device=base.device)+.5)/side
    yy, xx = torch.meshgrid(axis, axis, indexing='ij')
    xy = torch.stack((xx, yy), -1).reshape(1, patches, 2)
    support = []
    for proposal in (base, reflected):
        corners = refinement.corners(refinement.clip_boxes(proposal, frame))
        inside = ((xy >= corners[:, None, :2]) & (xy <= corners[:, None, 2:])).all(-1) & valid
        empty = ~inside.any(-1)
        if empty.any():
            distance = (xy-proposal[:, None, :2]).square().sum(-1).masked_fill(~valid, torch.inf)
            inside[empty] = False
            inside[empty, distance[empty].argmin(-1)] = True
        support.append((score_maps*inside[:, None]).sum(-1)/inside.sum(-1)[:, None].clamp_min(1))
    advantage = support[1]-support[0]
    agreement = refinement.aligned_iou(refinement.clip_boxes(base, frame),
                                     refinement.clip_boxes(reflected, frame))
    mean = (base+reflected)/2
    consensus = torch.where((agreement >= .5)[:, None], mean, base)
    pred = dict(original=base, flip=reflected, mean=mean, consensus_mean=consensus,
                original_clipped=refinement.clip_boxes(base, bounds),
                consensus_clipped=refinement.clip_boxes(consensus, bounds))
    policies = dict(original_map=advantage[:, 0] > .02,
                    flipped_map=advantage[:, 1] > .02,
                    both_maps=(advantage > .02).all(-1))
    for name, accept in policies.items():
        chosen = torch.where((accept & ~skip)[:, None], reflected, base)
        merged = torch.where((agreement >= .5)[:, None], mean, chosen)
        pred[name] = merged
        pred[name+'_clipped'] = refinement.clip_boxes(merged, bounds)
    return dict(pred=pred, score_advantage=advantage, agreement=agreement,
                skip=skip, image_bounds=bounds)
