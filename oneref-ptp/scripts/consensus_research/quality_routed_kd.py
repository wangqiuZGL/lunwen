"""Training-only diagnostic loss. No inference changes or novelty claim."""
import torch

from run_spatial_readout_probe import iou_giou


def quality_gate(teacher, original, gt, minimum_iou):
    # All labels and reference boxes are training-only, detached constants.
    with torch.no_grad():
        teacher_iou = iou_giou(teacher.detach(), gt.detach(), evaluation=True)[0]
        base_iou = iou_giou(original.detach(), gt.detach(), evaluation=True)[0]
        return (teacher_iou >= minimum_iou) & (teacher_iou-base_iou > .01)


def routed_kd(pred, teacher, original, gt, arm):
    if arm == 'native':
        return pred.float().sum()*0
    if arm not in ('anchored_quality', 'accepted_only', 'strict_quality'):
        raise ValueError('Unknown arm '+arm)
    gate = quality_gate(teacher, original, gt, .75 if arm == 'strict_quality' else .5)
    target = torch.where(gate[:, None], teacher, original) if arm == 'anchored_quality' else teacher
    target = target.detach()
    error = (pred.float()-target).abs().sum(-1)+(1-iou_giou(pred.float(), target)[1])
    # Full-batch mean preserves a fixed per-example coefficient. Sparse routing
    # intentionally lowers total KD pressure; it is not a pure teacher-quality test.
    return error.mean() if arm == 'anchored_quality' else (error*gate.to(error.dtype)).mean()
