"""Check every train record against the original segmentation and validity rules."""
from data104 import D,source,sha
from data95 import mask56,geometry,box448
import multiprocessing as mp
import torch,json,time
def examine(j):
    r=train[j]
    _,w,h,l,t=geometry(r)
    def frac(start,size):
        return ((grid+16).clamp(max=start+size)-grid.clamp(min=start)).clamp_min(0)/16
    valid=frac(t,h)[:,None]*frac(l,w)[None,:]
    m=torch.nn.functional.avg_pool2d(mask56(r)[None,None],2)[0,0]
    b=box448(r)
    if not (m.sum()>0 and (m<=valid+1e-5).all() and torch.isfinite(b).all() and (b[2:]>0).all()):
        raise ValueError(j)
    return j
if __name__=='__main__':
    if not __debug__:raise RuntimeError()
    torch.set_num_threads(1)
    grid=torch.arange(28)*16
    c=source()
    train=c.train
    with mp.get_context('fork').Pool(8) as pool:
        for n,j in enumerate(pool.imap(examine,c.idx['train'],chunksize=64),1):
            assert j==c.idx['train'][n-1]
            if n%20000==0:print(time.ctime(),n,flush=True)
    assert n==113701
    (D/'masks.json').write_text(json.dumps(dict(count=n,registry=sha(D/'images.json'))))
    print('masks passed',n,flush=True)
