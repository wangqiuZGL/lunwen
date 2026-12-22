"""Training-only objective. Inputs are pre-matched, geometrically aligned pairs."""
import torch
def box_metric(pred,gt):
    def sides(b):return b[:,:2]-.5*b[:,2:],b[:,:2]+.5*b[:,2:]
    x,y=sides(pred);a,b=sides(gt)
    inter=(torch.minimum(y,b)-torch.maximum(x,a)).clamp_min(0).prod(-1)
    union=(y-x).prod(-1)+(b-a).prod(-1)-inter
    cover=(torch.maximum(y,b)-torch.minimum(x,a)).prod(-1)
    return (pred-gt).abs().sum(-1)+1-inter/union.clamp_min(1e-8)+(cover-union)/cover.clamp_min(1e-8)

def aggregate(z,f):
    return torch.bmm(z.float().softmax(-1).unsqueeze(1),f.float()).squeeze(1)

def cross_loss(logits,features,gt,quality,head):
    """B x 2 x spatial logits; B x 2 x spatial x C features. One GT per pair.
    Only the poor expression receives gradients from this term.
    Supply a frozen head for the extra loss and a detached IoU per expression.
    """
    assert logits.shape==features.shape[:3] and logits.shape[1]==2
    assert quality.shape==logits.shape[:2] and gt.shape==(len(logits),4)
    ix,j=torch.where((quality.detach()<.5)&(quality.detach().flip(1)>=.75))
    if ix.numel()==0:return 0.*(features.sum()+logits.sum())
    u=aggregate(logits[ix,j],features[ix,1-j].detach())
    v=aggregate(logits[ix,1-j].detach(),features[ix,j])
    pred=head(torch.cat((u,v)))
    return box_metric(pred,gt[ix].repeat(2,1)).mean()
