"""Independent FP32 cross-check of the training scan and the size of an extra loss.
No optimizer, no held-out/test predictions, no model inference.
"""
from gradient_scan import D,r,torch,json,checked,F,rival_mass
from data95 import box448
from geometry95 import overlap
import hashlib, math, sys
torch.set_num_threads(2)
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def frac(t,L):
    g=torch.arange(28)*16
    return ((g+16).clamp(t,t+L)-g.clamp(t,t+L))/16

def score_terms(z,m,wh):
    # All quantities replicated per-expression, before reduction over groups.
    a=m.reshape(-1,2,2,784)
    exclusive=(a-a.flip(1)).clamp_min(0)
    normalized=exclusive/exclusive.sum(3,keepdim=True).clamp_min(1e-6)
    margin=((normalized-normalized.flip(1))*z.reshape_as(a)).sum(-1)
    eligible=(exclusive.sum(3)>.05).all(2).all(1)
    ranks=F.softplus(1-margin)
    weak=-torch.logsumexp(-margin,2)+math.log(2)
    switch=F.softplus(2-weak.sum(1))
    w=wh.float()
    s=(448*w/w.amax(1,keepdim=True)).round()
    l=(448-s)//2
    v=(frac(l[:,1,None],s[:,1,None])[:,:,None]*frac(l[:,0,None],s[:,0,None])[:,None,:]).flatten(1)
    truth=(m/v.clamp_min(1e-6)).clamp(0,1)
    prob=z.sigmoid()
    seg=1-(2*(prob*m).sum(1)+1)/((prob*v+m).sum(1)+1)
    seg=seg+(F.binary_cross_entropy_with_logits(z,truth,reduction='none')*v).sum(1)/v.sum(1)
    pos=exclusive.flatten(0,2)
    neg=exclusive.flip(1).flatten(0,2)
    center=torch.arange(28)*16+8
    inside=(center>=l[:,:,None])&(center<(l+s)[:,:,None])
    valid=(inside[:,1,:,None]&inside[:,0,None,:]).reshape(-1,784)
    wgt=z.masked_fill(~valid,-1.e4).softmax(1)
    T=(pos*wgt).sum(1)
    R=(neg*wgt).sum(1)
    active=((pos*valid).sum(1)>.05)&((neg*valid).sum(1)>.05)
    raw=(torch.log1p(R/T.clamp_min(1e-30))*active).sum()/active.sum().clamp_min(1)
    actual=rival_mass(z,m,wh,len(m))
    assert torch.allclose(raw,actual,rtol=2.e-5,atol=1.e-7)
    rank=(ranks.mean((1,2))*eligible).sum()/eligible.sum()
    pair=(switch*eligible).sum()/eligible.sum()
    # With 16 paired rows per full batch of 32, their mask terms have 1/2 weight.
    # Box gradients and the unpaired rows are not represented here.
    def grad(x):return torch.autograd.grad(x,z,retain_graph=True)[0]
    rank_g=grad(rank)
    new_g=grad(.125*actual)
    approx_g=grad(.25*rank+.125*pair+.5*seg.mean())
    return dict(margin=margin.flatten().detach(),T=T.detach(),R=R.detach(),active=active,
                rank_valid=eligible,
                rank_g=rank_g,new_g=new_g,approx_g=approx_g)

def audit(cache,partial=False):
    db=checked(r/'20261218-full90/app/inputs/instances_nogoogle.json')['train']
    pilot=set(checked(r/'20261220-exp92/pilot.json')['rows']['pilot'])
    raw=r/'20261221-exp98/result/scan_rows.json'
    weight=r/'20261221-exp96/result/P/model10.pt'
    assert sha(raw)=='8e8c03d0e5fe2286f9371eb2d831ba86c3b288ca440c12ead4b67cd6a73a9d90'
    assert sha(weight)=='df88f5b2d2624030a5d9715895045b18ea7f4bc158a135515a719c8902bab4b7'
    data=json.loads(raw.read_bytes())
    records=data['rows']
    field=data['names']
    packs=[];gt=[];orig=[];mass=[]
    ids=list(dict.fromkeys(x[0] for x in records))
    assert len(ids)==512
    for ix,i in enumerate(ids):
        p=cache/f'{i}.pt'
        if partial and not p.exists():continue
        x=torch.load(p,map_location='cpu',weights_only=True)
        rows=records[4*ix:4*ix+4]
        assert x['id']==i and x['pairs']==[(a[1],a[2]) for a in rows]
        assert all(a[0]==i and a[1] in pilot and db[a[1]]['image_id']==i for a in rows)
        assert all(a[2]<len(db[a[1]]['expressions']) for a in rows)
        packs.append(x)
        for a in rows:
            gt.append(box448(db[a[1]]))
            orig.append(a[field.index('old')])
            mass.append(a[field.index('mass')])
    assert len({p['sha'] for p in packs})==1
    assert cache.name=='logits99-'+packs[0]['sha'][:12]
    def block(k): return torch.cat([p[k] for p in packs])
    gt=torch.stack(gt)
    iou=overlap(block('coarse'),gt)
    pred=overlap(block('final'),gt)
    passed=iou>=.5; prev=torch.tensor(orig)
    n=len(gt)
    stats=score_terms(block('z').requires_grad_(True),block('mask'),block('wh'))
    T,R=stats['T'],stats['R']
    old=stats['margin']
    weak=old<1
    miss=(R>T)&stats['active']
    hidden=miss&~weak
    def count(x):return int(x.sum().item())
    def med(x):return float(x.double().quantile(.5)) if len(x) else None
    rg,ng,bg=[stats[k] for k in ('rank_g','new_g','approx_g')]
    # Undo global averaging when applying the per-image thresholds in gradient_scan.
    assert (stats['active'].reshape(-1,4).all(1)==stats['active'].reshape(-1,4).any(1)).all()
    live=(rg.norm(dim=1)*stats['rank_valid'].sum()>1e-8)&(ng.norm(dim=1)*8*(stats['active'].sum()/4)>1e-8)
    cos=F.cosine_similarity(rg,ng,dim=1,eps=1.e-15)
    group=((R>T).view(-1,2,2))
    no_support=(T+R)<1e-8
    # Distribution of gradient energy over data, not gradients of encoder parameters.
    e=ng.square().sum(1)
    def share(m):return float(e[m].sum()/e.sum().clamp_min(1.e-30))
    info=dict(images=len(packs),phrases=n,optimizer_updates=0,
              cpu_initial_misses=count(~passed),historical_initial_misses=count(prev<.5),final_misses=count(pred<.5),
              threshold_disagreement=count(passed!=(prev>=.5)),mean_iou_abs_difference=float((iou-prev).abs().mean()),
              mean_rival_mass_abs_difference=float((R-torch.tensor(mass)).abs().mean()),
              margin_below_one=count(weak&stats['active']),mass_lost=count(miss),both=count(weak&miss),
              unsupported_mass_lost=count((R>T)&~stats['active']),
              missed_by_old_margin=count(hidden),hidden_images=count(hidden.reshape(-1,4).any(1)),
              mass_lost_final_misses=count(miss&(pred<.5)),low_support=count(no_support),
              active=count(live),valid_rows=count(stats['active']),old_valid_groups=count(stats['rank_valid']),median_cos=med(cos[live]),
              median_cos_lost=med(cos[miss&live]),joint_miss_images=count(group.any(2).all(1)),
              grad_energy_hidden=share(hidden),grad_energy_mass_lost=share(miss),grad_energy_wrong=share(pred<.5),
              auxiliary_over_map_grad=float(ng.norm()/bg.norm()),
              cache=cache.name,partial=partial)
    if not partial:
        check=json.loads((D/'grad_scan.json').read_bytes())
        assert check['sha']==packs[0]['sha']
        assert info['images']==512 and info['phrases']==2048
        assert check['hidden']==info['missed_by_old_margin'] and check['mass_lost']==info['mass_lost']
        assert abs(info['median_cos']-check['median_cos'])<1.e-4
        (D/'scan_audit.json').write_text(json.dumps(info,indent=2)+'\n')
    print(json.dumps(info,indent=2))
if __name__=='__main__':
    partial='--partial' in sys.argv
    name=sys.argv[-1] if partial else json.loads((D/'grad_scan.json').read_bytes())['cache']
    audit(r.parent/'tmp'/name,partial)
