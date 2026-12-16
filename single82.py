"""Candidate only. Reuse S's actual auxiliary mask logits and original box head."""
import torch
from consensus82 import Consensus82,clip

def second_box(model,values,scores,padding):
    # A patch partially overlapping the real image is weighted by its valid fraction.
    valid=torch.nn.functional.avg_pool2d(1-padding.float().reshape(-1,1,384,384),16,16).flatten(1)
    z=model.auxiliary78.mask_logits(scores).sigmoid()*valid
    assert (z.sum(1)>0).all()
    weights=z/z.sum(1,keepdim=True)
    return model.bbox_embed((weights.unsqueeze(-1)*values[:,1:]).sum(1)).sigmoid()

@torch.no_grad()
def predict(model,image,text,wh):
    assert not model.training and model.auxiliary78.arm=='S'
    # Eager inference, no concurrent use of this model during capture.
    buf={}
    a=model.auxiliary78
    old=a.pool_weights
    assert 'pool_weights' not in vars(a)
    def tap(scores):
        buf['scores']=scores
        return old(scores)
    def record(module,inputs,output):
        buf['values']=output
    handle=model.visu_proj.register_forward_hook(record)
    a.pool_weights=tap
    try:
        box=model(image.tensors,image.mask,text)[0]
    finally:
        del a.pool_weights
        handle.remove()
    other=second_box(model,buf['values'],buf['scores'],image.mask)
    return dict(S=box,clip=clip(box,wh).float(),mask=other,mean=(box+other)/2,
                consensus=Consensus82()(box,other,wh).float())

