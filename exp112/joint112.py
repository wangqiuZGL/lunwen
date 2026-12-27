"""Shared OneRef response, residual instance query and four-edge refinement."""

import torch
from torch import nn
import torch.nn.functional as F

from full_head110 import stretched_box


def canvas_size(wh):
    wh = wh.float()
    size = (384 * wh / wh.amax(dim=1, keepdim=True)).round()
    return size, (384 - size) // 2


def padded_box(box, wh):
    size, offset = canvas_size(wh)
    return torch.cat(((box[:, :2] * size + offset) / 384, box[:, 2:] * size / 384), 1)


def mask_on_canvas(stretched_mask, wh, side=96):
    size, offset = canvas_size(wh)
    axis = (torch.arange(side, device=wh.device, dtype=torch.float32) + .5) * (384 / side)
    y, x = torch.meshgrid(axis, axis, indexing="ij")
    grid = (torch.stack((x, y), -1) - offset[:, None, None]) / size[:, None, None]
    mask = F.grid_sample(stretched_mask[:, None], 2 * grid - 1, mode="nearest", align_corners=False)
    return F.adaptive_avg_pool2d(mask, (24, 24))[:, 0]


def unpack_native(net, tokens):
    """Use the pretrained OneRef similarity projections with the 111 token stream."""
    visual, words = tokens[:, :577], tokens[:, 577:]
    match_visual = F.normalize(net.vision_head(visual[:, 1:]), dim=-1)
    match_text = F.normalize(net.language_head(words[:, :1]), dim=-1)
    score = (match_visual * match_text).sum(-1)
    patch = net.visu_proj(visual[:, 1:])
    return visual[:, 1:].transpose(1, 2).reshape(-1, 768, 24, 24), words, score, patch


class SharedResponse(nn.Module):
    def __init__(self, query_width):
        super().__init__()
        self.log_scale = nn.Parameter(torch.zeros(()))
        self.bias = nn.Parameter(torch.zeros(()))
        self.query = nn.Linear(768, query_width, bias=False)
        nn.init.zeros_(self.query.weight)

    def scale(self):
        return self.log_scale.clamp(-4, 4).exp()

    def forward(self, score, patches, valid):
        scaled = self.scale() * score.float()
        valid = valid.flatten(1).float()
        patch_weights = (scaled + valid.clamp_min(1e-8).log()).masked_fill(valid <= 0, -torch.inf)
        pooled = torch.einsum("bn,bnc->bc", patch_weights.softmax(-1), patches.float())
        return self.query(pooled)[:, None], (scaled + self.bias).reshape(-1, 24, 24)


def refine_box(edge, edge_profiles, coarse, wh, score, response):
    native = padded_box(coarse, wh)
    profiles = edge_profiles(native, wh, score, response.scale(), response.bias)
    refined = edge(profiles, native)
    # Transfer only the residual so zero edge offsets recover the original box exactly.
    return coarse + (stretched_box(refined, wh) - stretched_box(native, wh))
