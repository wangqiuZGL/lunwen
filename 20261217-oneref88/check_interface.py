"""Synthetic CPU interface check only. Does not read checkpoints or train."""
from pathlib import Path
import sys,torch,json
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'20261217-mixed87'))
from auxiliary_interface78 import AuxiliaryInterface78
from edge84 import Edge84
torch.manual_seed(87001)
torch.set_num_threads(1)
with torch.no_grad():
    a=AuxiliaryInterface78('S')
    sim=torch.rand(3,576)*2-1
    f=torch.randn(3,576,768)
    def pool(p):
        return (p.unsqueeze(-1)*f).sum(1)
    native=pool(sim.softmax(-1))
    assert torch.equal(pool(a.pool_weights(sim)),native)
    assert torch.equal(a.mask_logits(sim),sim)
    b=torch.tensor([[.5,.5,.4,.4],[.2,.4,.1,.1],[.8,.7,.12,.2]])
    wh=torch.tensor([[640,480],[640,640],[480,640]])
    net=Edge84().eval()
    from edge84 import sample
    x=sample(b,wh,sim,1.,0.,'edge')
    assert torch.equal(net(x,b),b)
    a.log_scale.fill_(1.)
    assert not torch.equal(pool(a.pool_weights(sim)),native)
    print('PASS: identity pooling, mask logits, pre-clip edge boxes, scale sensitivity')
