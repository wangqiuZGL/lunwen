"""Train-only exact box/cell targets; no teacher boxes or inference changes."""
import math

import torch
import torch.nn.functional as F


def box_patch_targets(boxes, patches, mode):
    side=math.isqrt(patches)
    if side*side != patches or mode not in ('center','coverage'):
        raise ValueError('Expected square grid and center/coverage mode')
    boxes=boxes.detach().float()
    lo=(boxes[:,:2]-boxes[:,2:]/2).clamp(0,1)
    hi=(boxes[:,:2]+boxes[:,2:]/2).clamp(0,1)
    axis=torch.arange(side,device=boxes.device,dtype=boxes.dtype)/side
    if mode=='coverage':
        x=(torch.minimum(hi[:,0,None],axis[None]+1/side)-torch.maximum(lo[:,0,None],axis[None])).clamp_min(0)*side
        y=(torch.minimum(hi[:,1,None],axis[None]+1/side)-torch.maximum(lo[:,1,None],axis[None])).clamp_min(0)*side
        return (y[:,:,None]*x[:,None,:]).clamp(0,1).flatten(1)
    centers=axis+.5/side
    x=(centers[None]>=lo[:,0,None])&(centers[None]<hi[:,0,None])
    y=(centers[None]>=lo[:,1,None])&(centers[None]<hi[:,1,None])
    result=(y[:,:,None]&x[:,None,:]).flatten(1).float()
    empty=~result.any(-1)
    if empty.any():
        # Keep nonzero training targets even for thinner-than-one-cell boxes.
        xy=((lo+hi)/2*side).floor().long().clamp(0,side-1)
        result[empty,xy[empty,1]*side+xy[empty,0]]=1
    return result


def aligned_mask_losses(scores, boxes, mode):
    scores=scores.float().flatten(1)
    target=box_patch_targets(boxes,scores.shape[-1],mode)
    prob=scores.sigmoid()
    # Coverage targets are the exact area mixture of positive and negative
    # focal losses; binary labels reduce to the original focal definition.
    positive=.25*(1-prob).square()*F.softplus(-scores)
    negative=.75*prob.square()*F.softplus(scores)
    focal=(target*positive+(1-target)*negative).mean()
    dice=(1-(2*(prob*target).sum(-1)+1)/(prob.sum(-1)+target.sum(-1)+1)).mean()
    return dict(loss_mrm_focal=20*focal,loss_mrm_dice=2*dice)
