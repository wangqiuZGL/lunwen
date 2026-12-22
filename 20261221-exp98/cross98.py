"""CPU-only, no optimizer. Replay two coarse boxes x two calibrated maps x two Edge84 heads.
Inputs are saved per-row raw boxes (cx,cy,w,h), calibrated logits (including bias) and width,height.
This utility does not load evaluation labels. Existing 96/97 archives lack per-row logits.
"""
from pathlib import Path
import os,sys,itertools
os.environ['CUDA_VISIBLE_DEVICES']=''
H=Path(__file__).resolve().parent
sys.path.insert(0,str(H.parent/'20261221-exp97/app'))
import torch
from edge95 import Edge84
from geometry95 import clip
torch.set_num_threads(2)

def heads():
    out={}
    for tag,src in [('P','20261221-exp96/result/P'),('R','20261221-exp97/result/R')]:
        weights=torch.load(H.parent/src/'model10.pt',map_location='cpu',weights_only=True)
        out[tag]=Edge84().eval()
        out[tag].load_state_dict({k[5:]:v for k,v in weights.items() if k.startswith('edge.')},strict=True)
    return out

@torch.no_grad()
def cross(c,z,wh,h,reference=None):
    assert set(c)==set(z)==set(h)=={'P','R'}
    assert wh.shape==(len(wh),2) and wh.min()>0
    for tag in ('P','R'):
        assert c[tag].shape==(len(wh),4) and z[tag].shape==(len(wh),784)
        assert torch.isfinite(c[tag]).all() and torch.isfinite(z[tag]).all()
    result={'c'+i:clip(c[i],wh.double()).float() for i in 'PR'}
    for i,j,k in itertools.product('PR',repeat=3):
        value=h[k].refine(c[i],wh,z[j],1.,0.)
        assert torch.isfinite(value).all()
        result[i+j+k]=value
    if reference is not None:
        for tag in 'PR':
            torch.testing.assert_close(result[tag*3],reference[tag],atol=2e-5,rtol=1e-4)
    return result

if __name__=='__main__':
    torch.manual_seed(98)
    h=heads()
    c={k:torch.tensor([[.45,.38,.22,.15],[.8,.32,.16,.32]]) for k in 'PR'}
    wh=torch.tensor([[640,480],[320,480]])
    sc=torch.randn(2,784)
    z={k:sc*12.-2 for k in 'PR'}
    ref={k:h[k].refine(c[k],wh,sc,12.,-2.) for k in 'PR'}
    result=cross(c,z,wh,h,ref)
    for k in 'PR':
        for ij in ('PP','PR','RP','RR'):
            assert torch.equal(result[ij+k],result[k*3])
    assert len(result)==10
    print('CPU unit check passed with two real edge checkpoints and synthetic boxes/maps. No evaluation result.')
