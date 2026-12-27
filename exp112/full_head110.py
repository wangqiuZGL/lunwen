"""OneRef feature bridge into the official InstanceVG REC head."""
import torch
import torch.nn.functional as F
from torch import nn


def padded_to_stretched(features, wh, out_side=20):
    """Map native OneRef letterbox features to InstanceVG square-stretch cells."""
    resized = (384*wh.float()/wh.amax(1,keepdim=True)).round()
    origin = (384-resized)//2
    cell = (torch.arange(out_side,device=features.device,dtype=torch.float32)+.5)/out_side
    y,x = torch.meshgrid(cell,cell,indexing='ij')
    location = torch.stack((x,y),-1)
    grid = 2*(origin[:,None,None,:]+resized[:,None,None,:]*location)/384-1
    return F.grid_sample(features,grid.to(features.dtype),align_corners=False,padding_mode='border')


class FeatureBridge(nn.Module):
    def __init__(self,width=768,rank=192):
        super().__init__()
        self.image = nn.Sequential(nn.Conv2d(width,rank,1),nn.GELU(),nn.Conv2d(rank,width,1))
        self.text = nn.Sequential(nn.Linear(width,rank),nn.GELU(),nn.Linear(rank,width))
        for branch in (self.image,self.text):
            nn.init.zeros_(branch[-1].weight)
            nn.init.zeros_(branch[-1].bias)

    def forward(self,visual,text,wh):
        visual = padded_to_stretched(visual,wh)
        return visual+self.image(visual),text+self.text(text)


def decode_box_and_mask(head,image_features,text_features,padding,query_residual=None):
    """Use the official submodules and expose tensors before inference detaches."""
    projected = head.img_embedding(image_features)
    words = head.lan_embedding(text_features)
    levels = list(head.neck(projected))
    masks,positions = zip(*(head.x_mask_pos_enc(f,f.shape[-2:]) for f in levels))
    query,point,attention,_ = head.query_generation(words,padding,projected)
    if query_residual is not None:
        query = query + query_residual
    decoder = head.decoder_transformer
    batch = image_features.size(0)
    # The CUDA kernel requires its internal batch tile to divide the physical batch.
    # This also covers a final partial batch without changing the model's predictions.
    adjusted = []
    for layer in decoder.modules():
        step = getattr(layer, 'im2col_step', None)
        if step is not None and batch % min(batch, step):
            adjusted.append((layer, step))
            layer.im2col_step = next(size for size in range(step - 1, 0, -1) if batch % size == 0)
    try:
        states,initial,references,*_ = decoder(
            levels,list(masks),list(positions),query,head.query_pos_embedding(point),point)
    finally:
        for layer, step in adjusted:
            layer.im2col_step = step
    last = states.shape[0]-1
    anchor = initial if last==0 else references[last-1]
    anchor = anchor.clamp(0,1)
    anchor = torch.log(anchor.clamp_min(1e-3)/(1-anchor).clamp_min(1e-3))
    delta = head.bbox_embed[last](states[last])
    if anchor.size(-1)==2:
        delta = torch.cat((delta[...,:2]+anchor,delta[...,2:]),-1)
    else:
        delta = delta+anchor
    pixel_features = head.unet_decoder(*reversed(levels))
    masks = torch.einsum('bqc,bchw->bqhw',states[last],pixel_features)
    return dict(box=delta[:,0].sigmoid(),mask=masks[:,0],point=point[:,0],
                attention=attention,cls=head.class_embed[last](states[last]))


def stretched_box(box,wh):
    """Convert OneRef padded cxcywh to square-stretched normalized cxcywh."""
    size = (384*wh.float()/wh.amax(1,keepdim=True)).round()
    offset = (384-size)//2
    return torch.cat(((box[:,:2]*384-offset)/size,box[:,2:]*384/size),dim=-1)


def original_target(xywh,wh):
    """Raw xywh ground truth clipped to the common original-image bounds."""
    tl = xywh[:,:2]
    br = tl+xywh[:,2:]
    xyxy = torch.cat((tl,br),1)
    return torch.minimum(xyxy.clamp_min(0),(wh-1).repeat(1,2))


def score_stretched(box,xywh,wh):
    """Acc@0.5 input with the same per-axis clipping used for 107."""
    wh,xywh,box = wh.double(),xywh.double(),box.double()
    tl,br = box[:,:2]-box[:,2:]/2,box[:,:2]+box[:,2:]/2
    pred = torch.cat((tl,br),1)*wh.repeat(1,2)
    pred = torch.minimum(pred.clamp_min(0),(wh-1).repeat(1,2))
    truth = original_target(xywh,wh)
    lo = torch.maximum(pred[:,:2],truth[:,:2])
    hi = torch.minimum(pred[:,2:],truth[:,2:])
    inter = (hi-lo).clamp_min(0).prod(1)
    area = (pred[:,2:]-pred[:,:2]).clamp_min(0).prod(1)
    target_area = (truth[:,2:]-truth[:,:2]).clamp_min(0).prod(1)
    return inter/(area+target_area-inter).clamp_min(1e-8)


def configure_phase(encoder,head,optimizer,epoch):
    joint = epoch>2
    encoder.requires_grad_(False)
    if joint:
        encoder.encoder.layers[-2:].requires_grad_(True)
    head.requires_grad_(joint)
    for group,rate in zip(optimizer.param_groups,(8e-5,1e-5,3e-6) if joint else (3e-4,0.,0.)):
        group['lr'] = rate
    return .15 if joint else .5
