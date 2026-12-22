"""Experiment78 score interfaces and numeric contracts; no job launch on import."""
import hashlib
import math
import torch
from torch import nn

ARMS = ('N', 'M', 'P', 'S', 'W', 'O')


def stream_seed(domain, stream, epoch):
    payload = f'oneref78/v1|{int(domain)}|{stream}|{int(epoch)}'.encode('utf-8')
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], 'big') & ((1 << 63)-1)


def seed_provenance(domain, stream, epoch):
    label = f'oneref78/v1|{int(domain)}|{stream}|{int(epoch)}'
    return dict(label=label,sha256=hashlib.sha256(label.encode('utf-8')).hexdigest(),
                seed63=stream_seed(domain,stream,epoch),
                numpy_mod32_if_seed_all=stream_seed(domain,stream,epoch)%(2**32))


class AuxiliaryInterface78(nn.Module):
    def __init__(self, arm):
        super().__init__()
        if arm not in ARMS:
            raise ValueError(f'Unknown arm: {arm}')
        self.arm = arm
        self.register_parameter('log_scale', nn.Parameter(torch.zeros(())) if arm in 'MPS' else None)
        self.register_parameter('bias', nn.Parameter(torch.zeros(())) if arm in 'MS' else None)
        self.set_full_stage(False)

    def set_full_stage(self, enabled):
        for parameter in self.parameters():
            parameter.requires_grad_(bool(enabled))

    def positive_scale(self):
        if self.log_scale is None:
            raise ValueError('This arm has no scale')
        value = self.log_scale.exp()
        if not bool(torch.isfinite(value)) or not bool(value > 0):
            raise FloatingPointError('Invalid learned positive scale; no clamp/fallback')
        return value

    def validate_scalars(self):
        if self.log_scale is not None:
            self.positive_scale()
        if self.bias is not None and not bool(torch.isfinite(self.bias)):
            raise FloatingPointError('Nonfinite auxiliary bias after optimizer update')

    def pool_weights(self, scores):
        if self.arm in ('P', 'S'):
            return (scores * self.positive_scale()).softmax(dim=-1)
        # Exact original pooling path for N/M/W/O, including dtype.
        return scores.softmax(dim=-1)

    def mask_logits(self, scores):
        scores = scores.float()
        if self.arm in ('M', 'S'):
            if not bool(torch.isfinite(self.bias)):
                raise FloatingPointError('Nonfinite mask bias')
            return self.positive_scale() * scores + self.bias
        return scores


def auxiliary_loss(scores, targets, focal_loss, dice_loss):
    if scores.ndim != 2 or scores.shape != targets.shape or scores.shape[-1] != 576:
        raise ValueError('Expected matching Bx576 scores and native targets')
    if not bool(torch.isfinite(scores).all()) or not bool(torch.isfinite(targets).all()):
        raise FloatingPointError('Nonfinite auxiliary input')
    if scores.shape[0] == 0 or not bool(((targets == 0) | (targets == 1)).all()):
        raise ValueError('Expected nonempty batch and original binary nearest targets')
    return 20*focal_loss(scores, targets, len(scores)) + 2*dice_loss(scores, targets, len(scores))


def score_norm_weight(scores, targets, tape_scale, tape_bias, focal_loss, dice_loss):
    """Conditional W control, differentiating transformed loss w.r.t. raw u."""
    with torch.autocast(device_type=scores.device.type, enabled=False), torch.enable_grad():
        u = scores.detach().float().requires_grad_(True)
        y = targets.detach().float()
        a = torch.as_tensor(tape_scale, device=u.device, dtype=torch.float32).detach()
        b = torch.as_tensor(tape_bias, device=u.device, dtype=torch.float32).detach()
        if a.numel() != 1 or b.numel() != 1 or not bool(torch.isfinite(a)) or not bool(
                torch.isfinite(b)) or not bool(a > 0):
            raise FloatingPointError('Invalid TRAIN tape scale or bias')
        g0 = torch.autograd.grad(auxiliary_loss(u, y, focal_loss, dice_loss), u)[0]
        g1 = torch.autograd.grad(auxiliary_loss(a*u+b, y, focal_loss, dice_loss), u)[0]
        n0 = torch.linalg.vector_norm(g0.float())
        n1 = torch.linalg.vector_norm(g1.float())
        if not bool(torch.isfinite(n0)) or not bool(torch.isfinite(n1)) or bool(n0 == 0):
            raise FloatingPointError('Zero/native or nonfinite score gradient norm')
        weight = (n1/n0).detach()
        if not bool(torch.isfinite(weight)):
            raise FloatingPointError('Nonfinite gradient-norm ratio; no epsilon/fallback')
    return weight, dict(native_norm=float(n0), affine_norm=float(n1), weight=float(weight))


def effective_batch_factor(step, micro, accumulation, total_queries, actual_count):
    if step < 1 or min(micro, accumulation, total_queries, actual_count) < 1:
        raise ValueError('Invalid accumulation dimensions')
    expected = min(micro, total_queries-(step-1)*micro)
    if actual_count != expected:
        raise ValueError('Observed microbatch size does not match fixed no-drop order')
    start = ((step-1)//accumulation)*accumulation*micro
    return actual_count/min(micro*accumulation, total_queries-start)


def optimizer_groups(model, interface, base_lr, weight_decay=1e-4, scalar_lr=1e-2):
    if scalar_lr != 1e-2 or weight_decay != 1e-4:
        raise ValueError('Fixed78 scalar LR and base weight decay cannot be overridden')
    scalars = [p for p in interface.parameters() if p.requires_grad]
    scalar_ids = {id(p) for p in interface.parameters()}
    model_ids = {id(p) for p in model.parameters()}
    if not scalar_ids <= model_ids:
        raise ValueError('Interface must be registered on model for checkpointing')
    base = [p for p in model.parameters() if p.requires_grad and id(p) not in scalar_ids]
    if not base:
        raise ValueError('No active base parameters')
    groups = [dict(params=base, lr=base_lr, weight_decay=weight_decay, role78='base')]
    if scalars:
        groups.append(dict(params=scalars, lr=scalar_lr, weight_decay=0., role78='scalar'))
    return groups


def update_base_lr(optimizer, base_lr):
    for group in optimizer.param_groups:
        if group['role78'] == 'base':
            group['lr'] = base_lr
        elif group['role78'] != 'scalar' or group['lr'] != 1e-2 or group['weight_decay'] != 0:
            raise ValueError('Optimizer group deviates from fixed scalar LR contract')


def stage_base_lr(epoch_index):
    if not 0 <= epoch_index < 10:
        raise ValueError('Only fixed 2+8 epochs permitted')
    frozen = epoch_index < 2
    offset, length, initial = (epoch_index, 2, 2.5e-4) if frozen else (epoch_index-2, 8, 3e-5)
    return initial*.5*(1+math.cos(math.pi*offset/length))
