"""Numerical regression for the 99 objective. Never runs a model or optimizer."""
from pathlib import Path
import argparse, hashlib, json, sys
import torch
from torch.nn import functional as F
D=Path(__file__).resolve().parent
UP=D.parent/'20261222-exp99-review'
sys.path.insert(0,str(UP))
import mass_loss

def stable_logmass(z,t,ok):
    # Give invalid rows a finite placeholder before the logsumexp backward pass.
    # No invalid row contributes to the reduction.
    values=(z+t.clamp_min(1.e-30).log()).masked_fill(t<=0,-torch.inf)
    return torch.logsumexp(torch.where(ok[:,None],values,0.),1)

def objective(z,masks,wh):
    # Independent reconstruction of the scan version on one or more intact groups.
    a=masks.reshape(-1,2,2,784)
    d=(a-a.flip(1)).reshape(-1,784)
    grid=torch.arange(28)*16+8
    s=(448*wh.float()/wh.amax(1,keepdim=True)).round()
    t=(448-s)//2
    inside=(grid>=t[:,:,None])&(grid<(s+t)[:,:,None])
    d=d*(inside[:,1,:,None]&inside[:,0,None,:]).flatten(1)
    pos=d.clamp_min(0)
    neg=(-d).clamp_min(0)
    ok=(pos.sum(1)>.05)&(neg.sum(1)>.05)
    def legacy(x):
        return torch.logsumexp(z+x.clamp_min(1.e-30).log().masked_fill(x<=0,-1.e4),1)
    def updated(x):
        return stable_logmass(z,x,ok)
    def reduce(f):
        return (F.softplus(f(neg)-f(pos))*ok).sum()/ok.sum().clamp_min(1)
    return reduce(legacy),reduce(updated),mass_loss.rival_mass(z,masks,wh,len(z))

def calculate(logits,m,wh,post):
    z=logits.detach().clone().requires_grad_(True)
    results=objective(z,m,wh)
    grads=[torch.autograd.grad(f,z,retain_graph=True)[0] for f in results]
    assert all(torch.isfinite(x).all() for x in [*grads,*results])
    index=1 if post else 0
    assert torch.equal(results[index],results[2]) and torch.equal(grads[index],grads[2])
    return [v.item() for v in results],grads

def examples(post):
    m=torch.zeros(4,784)
    m[:2,0]=1
    m[2:,1]=1
    wh=torch.full((4,2),448.)
    z=torch.zeros_like(m)
    z[:2,1]=4
    z[2:,0]=4
    base,g=calculate(z,m,wh,post)
    z[:,77]=20000.
    extreme,h=calculate(z,m,wh,post)
    assert abs(extreme[0]-base[0])>3 and extreme[1]==base[1]
    assert torch.equal(g[1],h[1]) and (h[1][:,2:]==0).all()
    for invalid in [torch.zeros_like(m),torch.ones_like(m),m*torch.tensor([1,1,0,0])[:,None]]:
        x,y=calculate(z,invalid,wh,post)
        assert x[1]==0 and y[1].abs().sum()==0
    mixed,gm=calculate(z.repeat(2,1),torch.cat((m,torch.zeros_like(m))),wh.repeat(2,1),post)
    assert mixed[1]==base[1] and torch.equal(gm[1][:4],g[1]) and gm[1][4:].abs().sum()==0
    return dict(expected=base[1],outside_legacy=extreme[0],outside_fixed=extreme[1],empty_and_mixed='pass')

def test(post,smoke):
    torch.set_num_threads(1)
    results=dict(synthetic=examples(post),updated_module=post)
    if not smoke:
        info=json.loads((UP/'grad_scan.json').read_bytes())
        cache=D.parent.parent/'tmp'/info['cache']
        assert info['images']==512 and info['phrases']==2048 and not info['smoke']
        rows=json.loads((D.parent/'20261221-exp98/result/scan_rows.json').read_bytes())['rows']
        dl=dg=peak=0.
        for j in range(0,len(rows),4):
            i=rows[j][0]
            x=torch.load(cache/f'{i}.pt',map_location='cpu',weights_only=True)
            assert x['id']==i and x['sha']==info['sha'] and x['pairs']==[(r[1],r[2]) for r in rows[j:j+4]]
            f,g=calculate(x['z'],x['mask'],x['wh'],post)
            peak=max(peak,x['z'].abs().max().item())
            dl=max(dl,abs(f[0]-f[1]))
            dg=max(dg,(g[0]-g[1]).abs().max().item())
        assert len(rows)==2048 and dl==0. and dg==0.
        results.update(cache=info['cache'],images=512,phrases=2048,max_abs_logit=peak,
                       max_loss_difference=dl,max_gradient_difference=dg,
                       module_sha256=hashlib.sha256((UP/'mass_loss.py').read_bytes()).hexdigest())
        if post:
            (D/'mass_stability.json').write_text(json.dumps(results,indent=2)+'\n',encoding='utf-8')
    print(results)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--before',action='store_true')
    p.add_argument('--smoke',action='store_true')
    args=p.parse_args()
    test(not args.before,args.smoke)
