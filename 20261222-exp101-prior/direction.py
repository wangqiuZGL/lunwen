"""No training. Test output-space gradients on the declared local training slice."""
from model101 import Model
from prepare import *
from cross_loss import cross_loss,aggregate,box_metric
import torch.nn.functional as F
import statistics
def probe(m,a):
    def head(x):
        for i in range(3):
            k='bbox_embed.layers.'+str(i)
            x=F.linear(x,m.w[k+'.weight'],m.w[k+'.bias'])
            x=x.relu() if i<2 else x.sigmoid()
        return x
    z,f=a['z'].requires_grad_(),a['f'].requires_grad_()
    gt,wh=a['target'],a['wh']
    orig=box_metric(head(aggregate(z[:1],f[:1])),gt).mean()
    extra=cross_loss(z[None],f[None],gt,a['iou'][None],head)
    direct=torch.autograd.grad(orig,(z,f))
    close=torch.autograd.grad(extra,(z,f))
    assert all((x[1]==0).all() and torch.isfinite(x).all() for x in direct+close)
    out={}
    for u,d,h in zip(('position','visual'),direct,close):
        out[u]=F.cosine_similarity(d.flatten(),h.flatten(),0).item()
    @torch.no_grad()
    def test(grad):
        zz,ff=[v[:1]-.01*v[:1].norm()*g[:1]/g[:1].norm().clamp_min(1e-12)
               for v,g in zip((z,f),grad)]
        coarse=head(aggregate(zz,ff))
        final=m.edge.refine(coarse,wh,zz/m.scale,m.scale,m.bias)
        return float(orig-box_metric(coarse,gt)[0]),float(overlap(final,gt)[0])
    iou=float(a['iou'][0])
    assert abs(test((0*z,0*f))[1]-iou)<1e-4
    for k,g in [('direct',direct),('cross',close),('sum',tuple(d+h for d,h in zip(direct,close)))]:
        loss,q=test(g)
        out[k]=dict(loss_reduction=loss,delta_iou=q-iou,hit=int(q>=.5))
    return out
def synthetic():
    torch.manual_seed(101)
    z=torch.randn(3,2,12,requires_grad=True)
    f=torch.randn(3,2,12,4,requires_grad=True)
    gt=torch.tensor([[.3,.5,.25,.2]]*3)
    q=torch.tensor([[.2,.8],[.9,.4],[.5,.9]])
    def value(z,f,q):return cross_loss(z,f,gt,q,torch.sigmoid)
    a=value(z,f,q)
    assert torch.allclose(a,value(z.flip(1),f.flip(1),q.flip(1)))
    g=torch.autograd.grad(a,(z,f))
    for v in g:
        assert v[0,1].abs().max()==v[1,0].abs().max()==v[2].abs().max()==0
        assert min(v[0,0].norm(),v[1,1].norm())>0
    b=value(z,f,torch.ones_like(q))
    assert b.item()==0 and all(t.abs().sum()==0 for t in torch.autograd.grad(b,(z,f)))
    print('synthetic gradients, no-op, reversal PASS')
def main():
    torch.set_num_threads(2);synthetic()
    ids=json.loads((cache/'training.json').read_bytes())
    assert len(set(ids))==64
    m=Model()
    results=[];miss=0
    for i in ids:
        a=load(cache/'train'/f'{i}.pt')
        miss+=a['miss']
        for item in a['pairs']:results.append(probe(m,item))
    info=dict(images=64,queries=256,pairs=128,miss=miss,eligible=len(results),updates=0)
    if results:
        for u in ['position','visual']:
            values=[r[u] for r in results]
            info[u]=dict(median_cosine=statistics.median(values),negative=sum(x<0 for x in values))
        for k in ['direct','cross','sum']:
            info[k]={v:statistics.mean(r[k][v] for r in results) for v in ['loss_reduction','delta_iou']}
            info[k]['hits']=sum(r[k]['hit'] for r in results)
    print(info)
    (D/'train_direction.json').write_text(json.dumps(info,allow_nan=False,indent=2)+'\n')
if __name__=='__main__':main()
