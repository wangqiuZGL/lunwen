"""Label-free 2x2 local/context feature readout, no model changes."""
import math
import torch
import torch.nn.functional as F


def read_regions(visual,boxes,bounds=None):
    b,n,c=visual.shape;side=math.isqrt(n)
    assert side*side==n
    # Two proposals, two contexts; explicit source/cell order in output metadata.
    if bounds is None:bounds=boxes.new_tensor([0.,0.,1.,1.]).expand(b,-1)
    expanded=[];valid=[]
    for scale in (1.,1.5):
        lo=(boxes[:,:,:2]-boxes[:,:,2:]*scale/2).clamp(0,1)
        hi=(boxes[:,:,:2]+boxes[:,:,2:]*scale/2).clamp(0,1)
        lo=torch.maximum(torch.minimum(lo,bounds[:,None,2:]),bounds[:,None,:2]);hi=torch.maximum(torch.minimum(hi,bounds[:,None,2:]),bounds[:,None,:2]);valid.append((hi>lo).all(-1))
        axis=boxes.new_tensor([.25,.75]);yy,xx=torch.meshgrid(axis,axis,indexing='ij')
        unit=torch.stack((xx,yy),-1)
        expanded.append(lo[:,:,None,None,:]+unit[None,None]*(hi-lo)[:,:,None,None,:])
    grid=torch.stack(expanded,2).reshape(b,8,2,2)*2-1
    image=visual.transpose(1,2).reshape(b,c,side,side)
    sampled=F.grid_sample(image.float(),grid.float(),mode='bilinear',padding_mode='border',align_corners=False)
    result=sampled.reshape(b,c,2,2,4).permute(0,2,3,4,1).contiguous()
    return result*torch.stack(valid,2)[:,:,:,None,None]


def extract_evidence(v0,v1,t0,t1,base,flip,bounds=None):
    boxes=torch.stack((base,flip),1)
    return dict(regions=torch.stack([read_regions(v0,boxes,bounds),read_regions(v1,boxes,bounds)],1),
                text_cls=torch.stack([t0,t1],1))
