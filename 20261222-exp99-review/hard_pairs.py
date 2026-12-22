"""96-P matched alternative. Replace only the existing rank term for paired rows."""
from collections import defaultdict
import torch
from torch.nn import functional as F
from data95 import Samples, key, mask56
from model96 import pooled_loss
from smoke import batch as original_batch

def compare_rank(z,own,competitors,available):
    """[N,784] scores and masks, [N,K,784] competing masks, [N,K] availability.
    Column 0 is the 96-P partner. The caller must construct training-only candidates.
    """
    assert z.shape==own.shape and z.size(1)==784 and z.size(0)%4==0
    assert competitors.shape==(*available.shape,784) and available.size(0)==len(z)
    assert available[:,0].all() and torch.equal(competitors[:,0],own.reshape(-1,2,2,784).flip(1).flatten(0,2))
    d=own[:,None]-competitors
    a,b=d.clamp_min(0),(-d).clamp_min(0)
    ok=available & (a.sum(-1)>.05) & (b.sum(-1)>.05)
    clean=ok[:,0].reshape(-1,4).all(1)
    u=a/a.sum(-1,keepdim=True).clamp_min(1.e-6)-b/b.sum(-1,keepdim=True).clamp_min(1.e-6)
    values=(u*z.float()[:,None]).sum(-1)
    # Empty original groups stay excluded. Resolve ties in favor of the original pair.
    index=values.detach().masked_fill(~ok,torch.inf).argmin(1)
    worst=values.gather(1,index[:,None]).squeeze(1)
    def rank(m):
        per_group=F.softplus(1-m).reshape(-1,4).mean(1)
        return (per_group*clean).sum()/clean.sum().clamp_min(1)
    return rank(values[:,0]),rank(worst),values[:,0],worst,clean.repeat_interleave(4)

class HardSamples(Samples):
    """Training-only rivals from the frozen pilot index. Validation uses normal rows."""
    def __init__(self,corpus,images,spec=None,split=None):
        super().__init__(corpus,images,spec=spec,split=split)
        if not self.training:
            return
        self.links=defaultdict(list)
        self.cache={}
        for pairs in corpus.links['pilot'].values():
            for a,b in pairs:
                self.links[a].append(b)
                self.links[b].append(a)
        self.width=max(map(len,self.links.values()))
        self.rep={k:corpus.alias[k][0][0] for k in self.links}
        pilot=set(corpus.fit['pilot'])
        assert all(j in pilot for j in self.rep.values())
        assert all(j in pilot for j,q,_ in spec)

    def _mask(self,k):
        if k in self.cache:
            return self.cache[k]
        t=self.rows[self.rep[k]]
        assert key(t)==k
        if len(self.cache)>=128:
            self.cache.clear()
        self.cache[k]=F.avg_pool2d(mask56(t)[None,None],2).flatten()
        return self.cache[k]

    def __getitem__(self,i):
        x=super().__getitem__(i)
        if not self.training:
            return x
        x['rivals']=torch.zeros(self.width,784)
        x['available']=torch.zeros(self.width,dtype=torch.bool)
        j,_,paired=self.spec[i]
        if paired:
            k=key(self.rows[j])
            other,_,flag=self.spec[i^2]
            partner=key(self.rows[other])
            assert flag and partner in self.links[k]
            order=[partner]+sorted(set(self.links[k])-{partner})
            x['rivals'][:len(order)]=torch.stack([self._mask(v) for v in order])
            x['available'][:len(order)]=True
        return x

def attach_rivals(result,b):
    m=result['count']
    for name in ('rivals','available'):
        result[name]=b[name][:m].to(result['mask'].device,non_blocking=True)
    return result

def hard_batch(b):
    return attach_rivals(original_batch(b),b)

def hard_objective(out,b,arm):
    base,terms=pooled_loss(out,b,arm)
    m=b['count']
    if arm=='A' or not m:
        return base,terms
    assert arm=='P'
    rank,hard,*_=compare_rank(out[2][:m],b['mask'][:m],b['rivals'],b['available'])
    # All switch, box, segmentation and consistency terms remain unchanged.
    # 'terms' keeps reporting the historical rank for reference.
    return base+.25*(hard-rank),terms
