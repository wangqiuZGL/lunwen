"""Fixed three-peak local readout; no labels or fitted parameters."""
import math
import torch
import torch.nn.functional as F


def windows(scores, valid, fixed=False):
    b,n=scores.shape;s=math.isqrt(n)
    assert s*s==n and valid.shape==scores.shape and valid.any(1).all()
    axis=torch.arange(s,device=scores.device);yy,xx=torch.meshgrid(axis,axis,indexing='ij')
    xy=torch.stack((xx,yy),-1).flatten(0,1)
    eligible=valid.clone();masks=[];indices=[]
    maxima=scores.reshape(b,1,s,s)==F.max_pool2d(scores.masked_fill(~valid,-torch.inf).reshape(b,1,s,s),3,1,1)
    maxima=maxima.flatten(1)&valid
    for k in range(3):
        if fixed:
            # Three centers across the valid-image bounding rectangle.
            lo=xy[None].expand(b,-1,-1).masked_fill(~valid[:,:,None],s).amin(1)
            hi=xy[None].expand(b,-1,-1).masked_fill(~valid[:,:,None],-1).amax(1)
            center=lo+(hi-lo)*scores.new_tensor([(k+1)/4,.5])
            idx=((xy[None]-center[:,None]).square().sum(-1).masked_fill(~valid,torch.inf)).argmin(1)
        else:
            candidates=eligible&maxima
            candidates=torch.where(candidates.any(1)[:,None],candidates,eligible)
            # If the valid map is too small, repeat a valid center explicitly.
            candidates=torch.where(candidates.any(1)[:,None],candidates,valid)
            idx=scores.masked_fill(~candidates,-torch.inf).argmax(1)
        distance=(xy[None]-xy[idx,None]).abs().amax(-1)
        masks.append((distance<=1)&valid);indices.append(idx)
        eligible &= distance>2
    return torch.stack(masks,1),torch.stack(indices,1)


def readout(scores, projected, valid, head, fixed=False):
    mask,indices=windows(scores,valid,fixed)
    weights=scores[:,None].expand_as(mask).masked_fill(~mask,-torch.inf).softmax(-1)
    pooled=torch.einsum('bkn,bnc->bkc',weights,projected)
    return head(pooled).sigmoid(),indices


def self_check():
    scores=torch.zeros(1,576);valid=torch.ones_like(scores,dtype=torch.bool)
    valid[:,:24]=False;scores[0,0]=100;scores[0,25]=10;scores[0,300]=9;scores[0,575]=8
    m,idx=windows(scores,valid)
    assert idx.tolist()==[[25,300,575]] and not (m&~valid[:,None]).any()
    assert (m.sum(-1)>0).all()
    tiny=torch.zeros_like(valid);tiny[:,50]=True
    m,idx=windows(scores,tiny);assert idx.tolist()==[[50,50,50]] and (m.sum(-1)==1).all()
    print('SPATIAL_SELF_CHECK_PASSED')


if __name__=='__main__':self_check()
