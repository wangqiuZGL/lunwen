"""Offline tests of the three losses using tensors only. No optimizer or weights."""
import torch
from pilot99 import objective,pooled_loss,read,D,source_lock
from mass_loss import rival_mass
def check():
    torch.set_num_threads(1)
    torch.manual_seed(99)
    n=32
    m=16
    z=torch.randn(n,784,requires_grad=True)
    masks=torch.zeros_like(z)
    for j in range(0,n,4):
        masks[j:j+2,100:120]=1.
        masks[j+2:j+4,250:290]=1.
    # Do not assume the same object occupies the same area as the other.
    gt=torch.tensor([[.18,.36,.1,.1],[.18,.36,.1,.1],[.73,.37,.13,.18],[.73,.37,.13,.18]]).repeat(8,1)
    x=(gt+.02).requires_grad_(True)
    y=(gt+.01).requires_grad_(True)
    out=([x],y,z)
    b=dict(gt=gt,mask=masks,count=m,valid=torch.ones_like(masks),wh=torch.full((n,2),448))
    plan=read(D/'protocol99.json')
    assert len({source_lock(k,plan) for k in ('reference','rank','mass')})==3
    base,stats=pooled_loss(out,b,'P')
    initial=pooled_loss(out,b,'A')[0]
    extra=rival_mass(z,masks,b['wh'],m)
    for branch,amount in (('reference',0.),('rank',.125*stats[0]),('mass',.125*extra)):
        main,_=objective(branch,out,b,'A')
        result,aux=objective(branch,out,b,'P')
        assert torch.equal(main,initial)
        assert torch.equal(aux,stats)
        assert torch.allclose(result,base+amount,rtol=1e-6)
        loss=main+(result-main)
        gz,gx,gy=torch.autograd.grad(loss,[z,x,y],retain_graph=True)
        assert all(v.isfinite().all() and v.norm()>0 for v in (gz,gx,gy))
        if branch=='reference':ref=gz
        else:assert torch.equal(gz[m:],ref[m:]) and not torch.allclose(gz[:m],ref[:m])
        assert torch.equal(objective(branch,out,dict(b,count=0),'P')[0],initial)
    print('OK: 32/16 batch, all branches, disjoint gradients, empty pairs, 96-P unchanged')
if __name__=='__main__':check()
