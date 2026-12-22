"""CPU tests using a synthetic encoder, a temporary optimizer and real archived validation results."""
import sys,os
os.environ['CUDA_VISIBLE_DEVICES']=''
from pathlib import Path
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here/'app'))
import tempfile,torch,json
from torch import nn
import model95,model96,compare96,run96

torch.set_num_threads(2)
class Dummy(nn.Module):
    def __init__(self,base):
        super().__init__()
        self.lora=nn.Linear(1,768)
    def forward(self,x,txt,wh):
        state=self.lora(x)
        return [state*.4,state*.8,state],state[:,:20],torch.zeros(len(x),20,dtype=torch.bool)

model95.Backbone=Dummy
def build(cls):
    torch.manual_seed(95001)
    return cls(None)
old=build(model95.Ground)
net=build(model96.PooledGround)
shared=set(net.state_dict())&set(old.state_dict())
assert all(torch.equal(net.state_dict()[k],old.state_dict()[k]) for k in shared)
x=torch.randn(4,784,1)
wh=torch.tensor([[640,480]]*4)
g=torch.tensor([[.2,.4,.1,.2]]*2+[[.7,.6,.2,.3]]*2)
m=torch.zeros(4,784)
m[:2,90:110]=1
m[2:,120:140]=1
b=dict(gt=g,count=4,mask=m,valid=torch.ones_like(m))
out=net(x,None,wh)
with torch.no_grad():
    ref=old(x,None,wh)
    torch.testing.assert_close(out[2],ref[2],atol=0,rtol=0)
p,parts=model96.pooled_loss(out,b,'P')
s,other=model95.loss(([out[0][0]]*4,out[1],out[2]),b,'C')
assert torch.equal(s,p) and torch.equal(parts,other)
b0=dict(b,count=0)
assert model96.pooled_loss(out,b0,'P')[0]==model96.pooled_loss(out,b0,'A')[0]
p.backward()
assert all(v.grad is not None and torch.isfinite(v.grad).all() for v in net.parameters())
assert net.encoder.lora.weight.grad.norm()>0
# Exact probability and gradient check for the conditional edge penalty on passing pairs.
fake=(g+torch.tensor([[.01,0,0,0],[0,0,0,0],[0,.01,0,0],[0,0,0,0]])).requires_grad_()
good,parts=model96.pooled_loss(([g],fake,4*m),b,'P')
assert parts[-1]==1 and parts[2]>0
good.backward()
assert fake.grad.norm()>0
# Isolated optimizer test on mock parameters only, not the experiment model.
mock=nn.Module()
mock.log_scale=nn.Parameter(torch.tensor(1.))
opt=torch.optim.AdamW(mock.parameters())
mock.log_scale.grad=torch.tensor(.5)
opt.step()
opt.state[mock.log_scale]['step'].fill_(710)
with tempfile.TemporaryDirectory() as root:
    f=Path(root)/'state.pt'
    run96.save(dict(net=mock.state_dict(),opt=opt.state_dict(),epoch=1,arm='P',stats={'ok':True},lock='test'),f)
    dest=nn.Module()
    dest.log_scale=nn.Parameter(torch.tensor(0.))
    opt2=torch.optim.AdamW(dest.parameters())
    assert run96.restore(dest,opt2,f,'test')==(1,{'ok':True})
    assert torch.equal(mock.log_scale,dest.log_scale)
    try:run96.restore(dest,opt2,f,'wrong')
    except AssertionError:pass
    else:raise RuntimeError('unmatched file accepted')
r=here.parent/'20261220-exp95/evidence'
read=compare96.read
plan=read(here/'app/protocol96.json')
rgb=read(here/'app/images96.json')
known=read(r/'comparison.json')
res={i:compare96.compare(r/'A',r/'C',i,rgb,plan) for i in (2,6,10)}
for i,z in res.items():
    k=known[str(i)]
    assert z['ci95']==k['delta_ci95'] and z['delta']==k['delta']
assert compare96.decide(res)
tie=compare96.compare(r/'C',r/'C',10,rgb,plan)
assert tie['ci95']==[0.,0.] and not compare96.decide({6:tie,10:tie})
summary=dict(initialized_shared_state_keys=len(shared),mock_gradients='ok',conditional_loss='ok',mock_resume='ok',
             reproduced_95_AC=True,zero_gain_rejected=True,experiment_optimizer_steps=0)
print(summary)
(here/'tests.json').write_text(json.dumps(summary,indent=2))
