"""Region-conditioned box readout from one OneRef encoder pass."""

import torch
from torch import nn
import torch.nn.functional as F


def global_readout(tokens, pooling_logits, box_head):
    """Run the existing full-image OneRef regression path."""
    weights = pooling_logits.softmax(dim=-1)
    pooled = (tokens * weights[..., None]).sum(dim=1)
    return pooled, box_head(pooled).sigmoid(), weights


def masked_pool(tokens, pooling_logits, support, fallback):
    """Normalize matching evidence within each soft spatial support."""
    support = support.float()
    available = support.gt(0).any(dim=-1)
    local_logits = pooling_logits[:, None].float() + support.clamp_min(1e-8).log()
    local_logits = local_logits.masked_fill(support <= 0, -torch.inf)
    local_logits = torch.where(available[..., None], local_logits, pooling_logits[:, None].float())
    weights = local_logits.softmax(dim=-1).to(tokens.dtype)
    pooled = torch.bmm(weights, tokens)
    return torch.where(available[..., None], pooled, fallback[:, None]), available


def conditional_readout(tokens, pooling_logits, support, valid_patches, box_head):
    """Use the same box head on full-image, instance and instance-erased features."""
    if (tokens.ndim != 3 or pooling_logits.shape != tokens.shape[:2]
            or valid_patches.shape != tokens.shape[:2] or support.ndim != 3
            or support.shape[0] != tokens.shape[0] or support.shape[-1] != tokens.shape[1]):
        raise ValueError('Expected [B,N,D] tokens, [B,N] scores and validity, [B,K,N] support')
    full, base_box, _ = global_readout(tokens, pooling_logits, box_head)
    footprint = valid_patches[:, None].float()
    included = support.float().clamp(0, 1) * footprint
    local, usable = masked_pool(tokens, pooling_logits, included, full)
    erased, has_context = masked_pool(tokens, pooling_logits, footprint - included, full)
    local_box = box_head(local).sigmoid()
    erased_box = box_head(erased).sigmoid()
    return dict(global_feature=full, local_feature=local, erased_feature=erased, base_box=base_box,
                local_box=torch.where(usable[..., None], local_box, base_box[:, None]),
                erased_box=torch.where(has_context[..., None], erased_box, base_box[:, None]),
                usable=usable, has_context=has_context)


class InstanceSupport(nn.Module):
    """Predict spatial supports from encoder tokens, without a separate box decoder."""

    def __init__(self, width, hidden=64, grid_size=24, count=6):
        super().__init__()
        if not 1 <= count <= grid_size ** 2:
            raise ValueError('Invalid number of candidates for the patch grid')
        self.grid_size = grid_size
        self.count = count
        self.center = nn.Linear(width, 1)
        self.query = nn.Linear(width, hidden)
        self.key = nn.Linear(width, hidden)
        positions = (torch.arange(grid_size, dtype=torch.float32) + .5) / grid_size
        y, x = torch.meshgrid(positions, positions, indexing='ij')
        self.register_buffer('coordinates', torch.stack((x, y), dim=-1).reshape(-1, 2))

    def forward(self, tokens, valid_patches, seed_indices=None):
        batch, patches, _ = tokens.shape
        if patches != self.grid_size ** 2 or valid_patches.shape != (batch, patches):
            raise ValueError('Instance support grid and encoder patches disagree')
        centers = self.center(tokens).squeeze(-1)
        if seed_indices is None:
            visible = centers.masked_fill(~valid_patches, -torch.inf)
            grid = visible.reshape(batch, 1, self.grid_size, self.grid_size)
            peaks = (grid == F.max_pool2d(grid, 5, stride=1, padding=2)).flatten(1) & valid_patches
            candidates = visible.masked_fill(~peaks, -torch.inf)
            values, seeds = candidates.topk(self.count, dim=1)
            present = values.isfinite()
        else:
            if (seed_indices.ndim != 2 or seed_indices.shape[0] != batch
                    or seed_indices.dtype != torch.long or (seed_indices < -1).any()
                    or (seed_indices >= patches).any()):
                raise ValueError('Training seeds must be patch indices or -1 for padding')
            seeds = seed_indices.clamp_min(0)
            present = (seed_indices >= 0) & valid_patches.gather(1, seeds)

        source = torch.gather(tokens, 1, seeds[..., None].expand(-1, -1, tokens.shape[-1]))
        q = F.normalize(self.query(source), dim=-1)
        k = F.normalize(self.key(tokens), dim=-1)
        logits = 8 * torch.bmm(q, k.transpose(1, 2))
        difference = self.coordinates[seeds][..., None, :] - self.coordinates[None, None]
        logits = logits - 8 * difference.square().sum(dim=-1)
        probability = logits.sigmoid() * present[..., None] * valid_patches[:, None]
        return dict(center_logits=centers, mask_logits=logits, support=probability, present=present)


class InstanceReadout(nn.Module):
    """OneRef extension with proposal masks and a learned switch-risk score."""

    def __init__(self, width, hidden=64, grid_size=24, count=6):
        super().__init__()
        self.proposal = InstanceSupport(width, hidden, grid_size, count)
        self.rank = nn.Sequential(nn.LayerNorm(2 * width + 13),
                                  nn.Linear(2 * width + 13, hidden), nn.GELU(), nn.Linear(hidden, 1))

    def from_support(self, tokens, pooling_logits, support, valid_patches, box_head):
        read = conditional_readout(tokens, pooling_logits, support, valid_patches, box_head)
        local_delta = read['local_feature'] - read['global_feature'][:, None]
        erase_delta = read['local_feature'] - read['erased_feature']
        original = read['base_box'][:, None].expand_as(read['local_box'])
        footprint = valid_patches[:, None].sum(-1, keepdim=True).clamp_min(1)
        size = (support * valid_patches[:, None]).sum(-1, keepdim=True) / footprint
        description = torch.cat((local_delta, erase_delta, original, read['local_box'],
                                 read['erased_box'], size.to(tokens.dtype)), dim=-1)
        return dict(**read, switch_logits=self.rank(description).squeeze(-1))

    def forward(self, tokens, pooling_logits, valid_patches, box_head, seed_indices=None,
                proposal_tokens=None):
        source = tokens if proposal_tokens is None else proposal_tokens
        candidates = self.proposal(source, valid_patches, seed_indices)
        return dict(**candidates, **self.from_support(tokens, pooling_logits, candidates['support'],
                                                      valid_patches, box_head))


def overlap(first, second):
    def ends(box):
        half = box[..., 2:].clamp_min(0) / 2
        return box[..., :2] - half, box[..., :2] + half

    lo, hi = ends(first)
    gt_lo, gt_hi = ends(second)
    intersect = (torch.minimum(hi, gt_hi) - torch.maximum(lo, gt_lo)).clamp_min(0).prod(-1)
    union = (hi - lo).prod(-1) + (gt_hi - gt_lo).prod(-1) - intersect
    return intersect / union.clamp_min(1e-8)


def readout_loss(output, target_box, target_masks, referred, center_targets, valid_patches,
                 strict_iou_weight=.25):
    """Supervise matching seeds with instance masks and compare against the base prediction."""
    def mean_on(values, use):
        return (values * use).sum() / use.sum().clamp_min(1)

    center_known = valid_patches & (center_targets >= 0)
    center_error = F.binary_cross_entropy_with_logits(output['center_logits'],
                                                       center_targets.clamp(0, 1).float(), reduction='none')
    mask_known = output['present'][..., None] & valid_patches[:, None]
    mask_error = F.binary_cross_entropy_with_logits(output['mask_logits'], target_masks.float(), reduction='none')
    prediction = output['support'].float()
    visible_label = target_masks * valid_patches[:, None]
    intersection = (prediction * visible_label).sum(-1)
    dice = 1 - (2 * intersection + 1) / (prediction.sum(-1) + visible_label.sum(-1) + 1)

    local = output['local_box']
    truth = target_box[:, None].expand_as(local)
    local_iou = overlap(local, truth)
    base_iou = overlap(output['base_box'], target_box)[:, None]
    local_risk = (local_iou.detach() >= .5).float() + strict_iou_weight * (local_iou.detach() >= .75).float()
    base_risk = (base_iou.detach() >= .5).float() + strict_iou_weight * (base_iou.detach() >= .75).float()
    better = local_risk > base_risk
    choice_weight = torch.where(local_risk != base_risk, 1., .25) * output['usable']
    switch_error = F.binary_cross_entropy_with_logits(output['switch_logits'], better.float(), reduction='none')
    box_error = F.smooth_l1_loss(local, truth, reduction='none').mean(-1) + 1 - local_iou
    return dict(center=mean_on(center_error, center_known),
                mask=mean_on(mask_error, mask_known) + mean_on(dice, output['present']),
                box=mean_on(box_error, referred & output['usable']),
                choice=mean_on(switch_error, choice_weight))


def choose_box(output, probability=.60):
    quality = output['switch_logits'].sigmoid().masked_fill(~output['usable'], -1)
    best, slot = quality.max(dim=1)
    candidate = output['local_box'][torch.arange(len(slot), device=slot.device), slot]
    return torch.where((best >= probability)[:, None], candidate, output['base_box'])
