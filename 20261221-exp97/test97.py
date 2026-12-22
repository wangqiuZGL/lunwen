"""CPU regression tests, no optimization."""
from pathlib import Path
import os,sys,tempfile,json
os.environ['CUDA_VISIBLE_DEVICES']=''
p=Path(__file__).resolve().parent
sys.path.insert(0,str(p/'app'))
import torch
from torch import nn
import model95,model96,compare97,run97,loss97
from geometry95 import xy
from edge95 import sample,Edge84
torch.set_num_threads(2)
torch.manual_seed(95001)
def rect(z):
    a,b=z.chunk(2,-1)
    return torch.cat(((a+b)/2,b-a),1)
a=torch.tensor([[.25,.25,.75,.75]]*5,requires_grad=True)
c=rect(a)
truth=torch.tensor([[.27,.25,.75,.75],[.05,.27,.75,.75],[.375,.125,.75,.75],
                    [.05,.05,.1,.1],[.44,.45,.441,.451]])
gt=rect(truth)
o,l,w,t,over=loss97.targets(c,gt)
assert not any(x.requires_grad for x in (o,l,w,t))
torch.testing.assert_close(o+l,a+truth)
torch.testing.assert_close(o[1],torch.tensor([.175,.25,.75,.75]))
assert over[1].tolist()==[True,False,False,False] and not over[2].any()
assert t[3]==0 and w[-1].min()>=1/28
grad={}
for arm in 'RDS':
    b=a.detach().clone().requires_grad_()
    value,stats=loss97.penalties(rect(a),rect(b),gt,arm)
    ga,gb=torch.autograd.grad(value,(a,b),allow_unused=True)
    assert torch.isfinite(ga).all() and not ga[3].any()
    if arm=='R':
        assert ga[1,0]>0 and ga[1,1]==0 and ga[0,0]==0 and gb[0,0]<0 and gb[1,0]>0
        assert not gb[3].any()
    if arm=='D':
        torch.testing.assert_close(gb,grad['R'][1])
        assert ga[0,0]<0 and ga[1,1]<0
    if arm=='S':assert gb is None and torch.equal(ga,grad['D'][0])
    grad[arm]=(ga,gb)
# Edge-only auxiliary branch must be isolated even after the edge network learns nonzero weights.
edge=Edge84()
with torch.no_grad():edge.delta.weight.normal_(0,.05)
z=torch.randn(1,784,requires_grad=True)
b=dict(wh=torch.tensor([[640,480]]),gt=gt[:1])
x=c[:1].detach().requires_grad_()
extra,_=loss97.auxiliary(edge,([x],None,z),b,'R')
gx,gz,gd=torch.autograd.grad(extra,(x,z,edge.delta.weight),allow_unused=True)
assert not gx.any() and gz is None and gd.abs().max()>0
class Dummy(nn.Module):
    def __init__(self,base):
        super().__init__()
        self.lora=nn.Linear(1,768)
    def forward(self,x,txt,wh):
        v=self.lora(x)
        return [v*.4,v*.8,v],v[:,:20],torch.zeros(len(x),20,dtype=torch.bool)
model95.Backbone=Dummy
from rival97 import RivalGround,rival_penalty
net=RivalGround(None)
plain=model96.PooledGround(None)
plain.load_state_dict(net.state_dict(),strict=True)
plain.eval()
net.eval()
loss=loss97.Loss97(net)
x=torch.randn(4,784,1)
wh=torch.tensor([[640,480]]*4)
g=torch.tensor([[.33,.4,.23,.31]]*2+[[.69,.55,.2,.3]]*2)
mask=torch.zeros(4,784)
mask[:2,40:64]=1
mask[2:,120:147]=1
with torch.no_grad():
    orig=plain(x,None,wh)
    alt=net(x,None,wh)
    for a1,a2 in zip((orig[0][0],orig[1],orig[2]),(alt[0][0],alt[1],alt[2])):
        torch.testing.assert_close(a1,a2,atol=0,rtol=0)
    assert net.features is None
net.train()
for count in (0,4):
    b=dict(gt=g,wh=wh,mask=mask,valid=torch.ones_like(mask),count=count)
    for arm in 'RSDQU':
        net.zero_grad(set_to_none=True)
        out=net(x,None,wh)
        main,_=loss(out,b,'A')
        old,parts=model96.pooled_loss(out,b,'P')
        torch.testing.assert_close(old,loss(out,b,'P')[0],rtol=0,atol=0)
        v,terms=loss(out,b,arm)
        assert torch.equal(parts,terms) and torch.isfinite(v) and v>=old
        (main+(v-main)).backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())
        assert net.encoder.lora.weight.grad.norm()>0
assert loss.n==10
# One rival dominates the readout. Removing it helps only the first two expressions.
from types import SimpleNamespace
k=100
mask=torch.zeros(4,784)
mask[:2,k]=1
mask[2:,k+1]=1
feat=torch.zeros(4,784,4)
g=torch.tensor([[.25,.50,.16,.24]]*2+[[.75,.50,.16,.24]]*2)
feat[:,k]=torch.logit(g[0])
feat[:2,k+1]=torch.logit(g[2])
feat[2:,k+1]=torch.logit(g[0])
mock=SimpleNamespace(grid=net.grid,features=feat.requires_grad_(),visu_proj=nn.Identity(),bbox_embed=nn.Identity())
z=torch.full((4,784),-20.)
z[:,k]=1
z[:,k+1]=4
z.requires_grad_()
coarse=g.flip(0).clone().requires_grad_()
b=dict(mask=mask,gt=g,wh=torch.ones(4,2)*448,count=4)
q,st=rival_penalty(mock,([coarse],None,z),b,'Q')
u,ust=rival_penalty(mock,([coarse],None,z),b,'U')
assert q>u and st[2]==.5 and st[1]==1
torch.testing.assert_close(st[3],st[4])
q.backward()
assert z.grad[0,k]<0 and z.grad[0,k+1]>0 and not z.grad[2:].any()
assert feat.grad is None and coarse.grad is None
b['mask'].zero_()
assert rival_penalty(mock,([coarse],None,z),b,'Q')[0]==0
# Exercise resume integrity without stepping any optimizer.
opt=torch.optim.AdamW(net.parameters())
opt.state[net.log_scale].update(step=torch.tensor(710.), exp_avg=torch.zeros_like(net.log_scale),
                                exp_avg_sq=torch.zeros_like(net.log_scale))
with tempfile.TemporaryDirectory() as temp:
    f=Path(temp)/'last.pt'
    run97.save(dict(net=net.state_dict(),opt=opt.state_dict(),arm='R',stats={},epoch=1,lock='test'),f)
    assert run97.restore(net,opt,f,'test','R')==(1,{})
    for lock,arm in [('bad','R'),('test','S')]:
        try:run97.restore(net,opt,f,lock,arm)
        except AssertionError:pass
        else:raise ValueError('unsafe resume')
read=compare97.read
ref=p/'app/reference'
other=p.parent/'20261220-exp95/evidence/C'
known=read(p.parent/'20261221-exp96/result/comparison96.json')['results']
inputs=[read(p/'app'/i) for i in ('images96.json','protocol96.json','valwh97.json')]
s={e:compare97.compare(other,ref,e,*inputs) for e in (2,6,10)}
import numpy as np
for e,z in s.items():
    np.testing.assert_allclose(known[str(e)]['ci95'],z['ci95']['acc50'],atol=1e-10)
    for k,v in known[str(e)]['delta'].items():assert abs(z['delta'][k]-v)<1e-9
tie=compare97.compare(ref,ref,10,*inputs)
assert all(x==[0,0] for x in tie['ci95'].values()) and not compare97.decide({6:tie,10:tie})['advance']
report=dict(passed=True,optimizer_steps=0,detached_edge=True,resume_guards=True,arms=['R','S','D','Q','U'],rival_gradients=True,identical_inference=True,
            no_gain_rejected=True,replay95vs96=s)
(p/'tests.json').write_text(json.dumps(report,indent=2))
print('passed',s[10]['delta'],s[10]['ci95'],s[10]['small75'])
