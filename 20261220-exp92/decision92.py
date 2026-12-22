"""Experiment 92 reference decision rules only. No backbone, optimization, CLI or files.
Shapes use B examples and K proposals APART from the protected 91 output.
Keep the inference interface free of labels and alternative queries.
"""
import torch
from torch.nn import functional as F

def _check(x,dim):
    if x.ndim!=dim or not torch.isfinite(x).all():
        raise ValueError("invalid shape or nonfinite tensor")

@torch.no_grad()
def outcomes(iou0, iou_k, threshold=0.5):
    """Supervise loss against the exact boxes the system will return.
    Label 0 = harm, 1 = unchanged binary outcome, 2 = repair.
    """
    _check(iou0,1); _check(iou_k,2)
    if iou_k.shape[0]!=len(iou0) or not (0<threshold<=1):
        raise ValueError("misaligned tensors or threshold")
    if min(iou0.min(),iou_k.min())<0 or max(iou0.max(),iou_k.max())>1.000001:
        raise ValueError("invalid IoU")
    return (iou_k>=threshold).long()-(iou0[:,None]>=threshold).long()+1

def decision_loss(logits,labels):
    _check(logits,3)
    if logits.shape[:-1]!=labels.shape or logits.shape[-1]!=3:
        raise ValueError("expected B by K by 3")
    return F.cross_entropy(logits.float().reshape(-1,3),labels.flatten())

def grouped_loss(pos,neg,valid,margin=.2,tau=.25):
    """pos,neg: [groups,4] logits for target,rival of a1,a2,b1,b2.
    Each row uses the two physical objects assigned to that query's predictions.
    Missing hits must be reported, never replaced by ground truth candidates.
    """
    _check(pos,2);_check(neg,2)
    if not (pos.shape==neg.shape==valid.shape and pos.size(1)==4
            and valid.dtype==torch.bool and tau>0):
        raise ValueError("expected aligned four-statement groups")
    # Worst of the four individual absolute margins. An easy statement cannot
    # compensate for a reversed ranking in a harder statement.
    keep=valid.all(1)
    if not keep.any():
        return (pos.sum()+neg.sum())*0.,keep
    deficits=margin-pos[keep].float()+neg[keep].float()
    softworst=tau*(torch.logsumexp(deficits/tau,1)-torch.log(pos.new_tensor(4.).float()))
    return F.softplus(softworst).mean(),keep

def choose(base,candidates,logits,threshold,temperature=1.):
    """Inference. All boxes are final and clipped, normalized (cx,cy,w,h).
    Returns untouched baseline on ties, exact selected prediction and index (0=keep).
    """
    _check(base,2);_check(candidates,3);_check(logits,3)
    if (base.shape!=(len(candidates),4) or candidates.size(2)!=4 or
        logits.shape!=(*candidates.shape[:2],3) or not 0<=threshold<=1 or
        not 0<temperature<=1e6 or base.dtype!=candidates.dtype or
        (base[:,2:]<=0).any() or (candidates[:,:,2:]<=0).any()):
        raise ValueError("invalid decision inputs")
    prob=(logits.float()/temperature).softmax(-1)
    advantage=prob[...,2]-prob[...,0]
    gain,k=advantage.max(1)
    index=torch.where(gain>threshold,k+1,0)
    out=torch.cat([base[:,None],candidates],1)
    return out[torch.arange(len(index),device=index.device),index],index,gain

def budget(iou0,iou_k,index):
    """One split. Average this table over splits to respect macro weighting."""
    change=outcomes(iou0,iou_k)-1
    if index.dtype!=torch.long or index.shape!=iou0.shape or index.min()<0 or index.max()>iou_k.shape[1]:
        raise ValueError("invalid decision indices")
    chosen=torch.cat([torch.zeros_like(index[:,None]),change],1).gather(1,index[:,None]).flatten()
    pct=lambda q:float(q.double().mean()*100)
    base=pct(iou0>=.5)
    fix=pct(chosen==1); harm=pct(chosen==-1)
    return dict(base=base,available=pct((change==1).any(1)),fix=fix,harm=harm,
                gain=fix-harm,final=base+fix-harm,switch=pct(index!=0))

if __name__=="__main__":
    torch.set_num_threads(1)
    t=torch.tensor
    base=t([[.2,.2,.1,.1]]*4)
    cand=t([[[.6,.6,.2,.2],[.7,.7,.3,.3]]]*4)
    logs=t([[[0.,0.,7.],[4.,2.,0.]],[[0.,4.,0.],[4.,1.,0.]],
            [[0.,0.,0.],[1.,2.,1.]],[[4.,0.,2.],[0.,0.,7.]]])
    out,idx,_=choose(base,cand,logs,0.)
    assert idx.tolist()==[1,0,0,2] and torch.equal(out[1:3],base[1:3])
    assert torch.equal(choose(base,cand,logs,1.)[0],base)
    i0=t([.49,.5,.8,.9]);ik=t([[.5,.1],[.4,.5],[.9,.3],[.75,.1]])
    labels=outcomes(i0,ik)
    assert labels.tolist()==[[2,1],[0,1],[1,0],[1,0]]
    assert torch.isfinite(decision_loss(logs,labels))
    result=budget(i0,ik,idx)
    assert result==dict(base=75.,available=25.,fix=25.,harm=25.,gain=0.,final=75.,switch=50.)
    a=torch.ones(2,4);b=torch.zeros_like(a);valid=a.bool();valid[1,3]=False
    loss,mask=grouped_loss(a,b,valid)
    assert mask.tolist()==[True,False]
    a[0,0]=-2.
    assert grouped_loss(a,b,valid)[0]>loss and grouped_loss(a,b,~valid)[0]==0
    assert torch.allclose(grouped_loss(a,b,valid)[0],grouped_loss(a.flip(1),b.flip(1),valid.flip(1))[0])
    print('PASS: CPU synthetic labels, threshold and tie behavior, exact keep, harm accounting, grouped margins.')
