"""CPU parity, deterministic graph and data checks. Never optimize."""
import torch
import torch.nn.functional as F
from pathlib import Path
from data93 import Samples,VAL,mask48
from frozen91 import read_weights,require
from model93 import Net
from loss93 import ARMS,allocation,base_loss,exchanges,extra,gradients
from torch.utils.data import default_collate


def loss_checks():
    weights=allocation(torch.tensor([[0,1,0,1],[0,0,1,1],[0,0,0,1],[.1,.7,.2,.8]]))
    torch.testing.assert_close(weights,torch.tensor([1.,0.,.5,6/7]))
    class TestReadout:
        def regressor(self,p,v):
            return (p[...,None]*v).sum(1)
    net=TestReadout()
    labels=torch.tensor([[.25,.5,.2,.2],[.75,.5,.2,.2]])
    good=labels.repeat_interleave(2,0)
    v=labels[None].repeat(4,1,1).requires_grad_()
    p=torch.tensor([[.15,.85],[.98,.02],[.8,.2],[.01,.99]],requires_grad=True)
    b=net.regressor(p,v)
    o=dict(p=p,v=v,logits=p.log(),spatial=p,coarse=b,box=b)
    x=dict(gt=good,paired=torch.ones(4,dtype=torch.bool),id=torch.ones(4),
           valid=torch.ones_like(p),mask=torch.eye(2).repeat_interleave(2,0))
    e=exchanges(net,o,x)
    bad=b.detach().clone()
    bad[0,0]=float('nan')
    try:
        exchanges(net,dict(o,coarse=bad),x)
    except ValueError as ex:
        require('nonfinite' in str(ex),'bad rejection')
    else:
        raise AssertionError('silent filtering of nonfinite teacher pair')
    require(e['q'].tolist()==[0,2],'teacher indices')
    e['w']=torch.tensor([.8,.2])
    for name in ('lp','lv'):
        gr=torch.autograd.grad(e[name].sum(),(p,v),retain_graph=True,allow_unused=True)
        live,dead=gr if name=='lp' else gr[::-1]
        require(dead is None and live[e['q']].abs().sum()>0 and live[e['t']].abs().sum()==0,'leak')
    for a in ARMS:
        l=extra(net,a,o,x,e,.6)
        require(torch.isfinite(l),'nonfinite '+a)
        if a!='B':
            metrics=gradients(base_loss(o,x),l,o)
            if a=='M':
                require(metrics['spatial'][1]>0,'mask gradient missing')
    require(torch.allclose(extra(net,'F',o,x,e),(.8*e['lp'][0]+.2*e['lv'][0]+
                                             .2*e['lp'][1]+.8*e['lv'][1])/2),'weighting')
    for flag in [True,False]:
        x['paired'].fill_(flag)
        z=exchanges(net,dict(o,coarse=good),x)
        require(not len(z['q']) and extra(net,'F',o,x,z)==0,'empty')
    return list(ARMS)


def parity(a,c,net):
    root=a.check_images
    batches=[]
    diffs={}
    for k in VAL:
        ds=Samples(c,root,split=k)
        i=next(i for i,r in enumerate(ds.rows) if (root/('COCO_train2014_%012d.jpg'%r['image_id'])).is_file())
        x=default_collate([ds[i]])
        ref=read_weights(a.base/('select_'+k+'.pt'))
        require(ref['cache']['row'][i]==x['row'][0],'reference order')
        torch.testing.assert_close(x['gt'][0],ref['cache']['target'][i],atol=1e-6,rtol=0)
        with torch.no_grad():
            o=net(x['image'],x['text'],x['wh'])
        errors=[(o[name][0]-t[i]).abs().max().item() for name,t in
                [('coarse',ref['cache']['pred']),('box',ref['predictions']['edge84001'])]]
        require(max(errors)<1e-4,'parity '+str(errors))
        diffs[k]=errors
        batches.append((x,ds.rows[i]))
    return diffs,batches[0]


def test_model(a,c):
    torch.manual_seed(93001)
    net=Net(a.base,a.spm).eval()
    arms=loss_checks()
    diffs,(x,r)=parity(a,c,net)
    # Differentiate one readout in isolation. No optimizer, no fit, no mutation.
    params={k:v for k,v in net.named_parameters() if v.requires_grad}
    require(len(net.lora)==16 and all(k.startswith(('lora.','fusion.')) for k in params),'frozen set')
    fake=torch.zeros_like(x['image'])
    o=net(fake,['a synthetic test'],x['wh'])
    g=torch.autograd.grad(o['box'].sum()+o['logits'].mean(),list(params.values()),allow_unused=False)
    norms={k:float(z.norm()) for k,z in zip(params,g)}
    require(all(torch.isfinite(z).all() for z in g),'nonfinite gradient')
    for prefix in ('fusion.spatial','fusion.value','lora.'):
        require(any(k.startswith(prefix) and n>0 for k,n in norms.items()),'missing gradient '+prefix)
    require(all(p.grad is None for p in net.parameters()),'unexpected parameter write')
    mask=mask48(r)
    require(mask.sum()>0,'empty real mask')
    return net,dict(max_errors=diffs,trainable=sum(t.numel() for t in params.values()),arms=arms,
                    input_gradient_paths=['spatial','value','LoRA'],teacher_gradients=False)


def integration(a,c,net):
    from infer93 import one
    from tempfile import TemporaryDirectory
    from types import SimpleNamespace
    from engine93 import (save,counts,forward,groups,factor,recover,protocol,checked_scan)
    from evaluate93 import reference,summary,interval
    from geometry93 import overlap
    cfg=SimpleNamespace(micro=4,precision='fp32')
    sample_ids=(581446,581839)
    spec=[(j,0,False) for j in c.fit['full'] if c.train[j]['image_id'] in sample_ids]
    ds=Samples(c,a.check_train,spec)
    examples=default_collate([ds[i] for i in range(len(ds))])
    require(set(examples['id'].tolist())==set(sample_ids),'sample training images')
    with torch.no_grad():
        row=ds[0]
        out=forward(cfg,net,default_collate([row]))
        require(torch.isfinite(base_loss(out,default_collate([row]))),'mask supervision')
        result=one(net,a.check_train/('COCO_train2014_%012d.jpg'%row['id']),row['text'])
        require(len(result)==4 and result[0]<result[2] and result[1]<result[3],'single query')
    refs={k:reference(a,c,k) for k in VAL}
    score=summary(c,refs,refs)
    require(abs(score['macro']['acc50']-87.151419)<1e-5,'metric parity')
    require(sum(x['strata']['wrong'][0] for x in score['splits'].values())==1019,'wrong group drift')
    require(sum(x['strata']['same'][0] for x in score['splits'].values())==991,'same-category drift')
    require(interval(c,refs,refs,50)['ci95']==[0,0],'paired statistic')
    fake=dict(image=torch.zeros(1,3,384,384),text=['synthetic'],wh=torch.tensor([[384,384]]))
    o=forward(cfg,net,fake,True)
    metrics=gradients(o['box'].sum(),o['logits'].sum()+o['v'].sum(),o)
    require(all(min(v[:2])>0 for v in metrics.values()),'microbatch gradient metrics')
    grad=torch.autograd.grad(o['box'].sum(),net.fusion.value.weight)[0]
    require(torch.isfinite(grad).all() and grad.abs().sum()>0,'checkpoint backward')
    require(abs(factor(1420,1420)-.1)<1e-6 and factor(71,1420)==1,'lr')
    opt=torch.optim.AdamW(groups(net))
    require(sum(len(g['params']) for g in opt.param_groups)==sum(p.requires_grad for p in net.parameters()),'parameter groups')
    require(not opt.state,'initialized state')
    with TemporaryDirectory() as root:
        f=Path(root)/'cpu.pt'
        save(f,dict(identity='test',epoch=0,step=0,delta=net.delta(),optimizer=opt.state_dict()))
        state=read_weights(f)
        require(recover(state,net,opt,'test',710)==0 and not opt.state,'resume')
        for key in net.delta():
            require(torch.equal(net.delta()[key],state['delta'][key]),'round trip')
        cfg.scan=Path(root)/'cpu.json'
        rows=[dict(image=i,w=.1 if i%2 else .9) for i in range(50)]
        save(cfg.scan,dict(protocol=protocol(cfg),rows=rows,summary=counts(rows),optimizer_steps=0,
                           n_images=512,n_pairs=1024))
        require(abs(checked_scan(cfg)-.5)<1e-6,'scan mean')
        require(not counts(rows[:-1])['passed'],'floor')
        for fn in (lambda:recover(state,net,opt,'different-arm',710),
                   lambda:Samples(c,root,split='testA_refcoco_unc')):
            try:
                fn()
            except ValueError:
                continue
            raise AssertionError('expected rejection')
    return dict(reference_only=score['macro'],steps=0,checkpoint_graph=True,train_mask_rows=len(ds),
                single_query=True,wrong_coarse=1019,same_category=991,
                resume_identity_checked=True,reject_test=True,scan_floor_checked=True)
