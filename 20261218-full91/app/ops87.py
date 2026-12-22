import torch,random,math
import numpy as np
from auxiliary_interface78 import optimizer_groups

def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)

def loss_on(runtime,batch,step):
    image,text,gt,mask=batch[:4]
    if not torch.isfinite(gt).all() or not (gt[:,2:]>0).all():raise ValueError('Invalid TRAIN GT; no filtering')
    image=image.to('cuda');gt=gt.cuda();mask=mask.cuda()
    with torch.cuda.amp.autocast(dtype=torch.bfloat16):
        outputs=runtime['model'](image.tensors,image.mask,text,training=True,
            enable_ref_mim=False,enable_ref_mlm=False,global_step=step)
    pred,contrast,scores,seg=outputs[:4]
    parts=runtime['one_ref_loss'](runtime['args'],pred.float(),gt,mask,contrast,
        visu_sim=runtime['model'].auxiliary78.mask_logits(scores),seg_mask=seg)
    value=sum(v for k,v in parts.items() if k.startswith('loss_'))
    if not torch.isfinite(value):raise FloatingPointError('Nonfinite loss')
    return value

def optimizer(runtime,stage,lr):
    model=runtime['model'];full=stage=='full'
    model.beit3.requires_grad_(full);model.auxiliary78.set_full_stage(full)
    runtime['args'].use_box_mask_constraints=full
    return torch.optim.AdamW(optimizer_groups(model,model.auxiliary78,lr))

