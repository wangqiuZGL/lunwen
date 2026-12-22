"""Exploratory scale selection on development split 0 only. No optimizers."""
from measure94 import *

def evidence(k,p):
    d=assemble(k,p,True)
    ref=read_weights(cfg.base/f'select_{k}.pt')['cache']
    idx={int(j):i for i,j in enumerate(ref['row'])}
    base=ref['scores'][[idx[int(j)] for j in d['row']]]
    x=read_weights(cache/f'views{p}_{k}.pt')
    prob=torch.stack([base,x['368'][:,8:],x['448'][:,8:]],1)*ref['scale']
    boxes=torch.stack([d[n] for n in ('91','368','448')],1)
    region=prob.add(ref['bias']).sigmoid()
    weights=prob.softmax(-1)
    lo,hi=boxes[:,:,:2]-boxes[:,:,2:]/2,boxes[:,:,:2]+boxes[:,:,2:]/2
    grid=torch.arange(24,dtype=torch.float)
    frac=(torch.minimum(grid+1,hi[...,None]*24)-torch.maximum(grid,lo[...,None]*24)).clamp(0,1)
    mask=(frac[:,:,0,None,:]*frac[:,:,1,:,None]).flatten(2)
    area=mask.sum(-1).clamp_min(1e-6)
    mass=weights@mask.transpose(1,2)
    softmask=(region@mask.transpose(1,2))*2/(region.sum(-1)[:,:,None]+area[:,None])
    selfmass=mass.diagonal(dim1=1,dim2=2)
    selfdice=softmask.diagonal(dim1=1,dim2=2)
    agree=overlap(boxes[:,:,None],boxes[:,None,:])
    consistency=agree.sum(2)-1
    concentration=1+(weights*weights.clamp_min(1e-10).log()).sum(2)/np.log(576)
    ids=torch.arange(len(boxes))
    def pick(score):
        return boxes[ids,score.argmax(1)]
    def conservative(score):
        best=score.argmax(1)
        iou=agree[ids,0,best]
        return torch.where((iou<.5)[:,None],boxes[ids,best],boxes[:,0])
    def vote(score):
        best=score.argmax(1)
        ok=(agree[ids,best]>=.5).float()
        z=ok*torch.tensor([2.,1.,1.])[None,:]
        return (boxes*z[:,:,None]).sum(1)/z.sum(1,keepdim=True)
    score=selfmass+selfdice+.5*concentration
    combined=score+.25*consistency
    cross=softmask.mean(1)+mass.mean(1)
    preds=dict(direct=d['91'],majority=d['consensus3'],strong=pick(score),
          quality_veto=conservative(score),quality_vote=vote(combined),cross=conservative(cross),
          pooled=conservative(combined),confidence=conservative(concentration),
          soft_dice=conservative(selfdice),mass=conservative(selfmass))
    return d,preds

def run(p,arms):
    rgb=checked(cfg.assets/'checks/rgb.json')
    per=defaultdict(dict)
    idx={}
    diffs=defaultdict(dict)
    reg={}
    for k in VAL:
        d,preds=evidence(k,p)
        gt=d['gt']
        idx[k]=[reg.setdefault(rgb[str(i)],len(reg)) for i in d['id'].tolist()]
        base=overlap(d['91'],gt)>=.5
        orig=overlap(d['coarse91'],gt)<.5
        groups=defaultdict(list)
        for i,image in enumerate(d['id'].tolist()):groups[image].append(i)
        errors=wrong(d['coarse91'],gt,groups)
        for name,z in preds.items():
            if name not in arms:continue
            a=overlap(z,gt)
            ok=a>=.5
            diffs[name][k]=ok.int()-base.int()
            per[name][k]=dict(a50=100*float(ok.double().mean()),a75=100*float((a>=.75).double().mean()),
              miou=100*float(a.double().mean()),fix=int((ok&~base).sum()),harm=int((base&~ok).sum()),
              fixed_wrong=int((ok&~base&errors).sum()),fixed_far=int((ok&~base&orig&(overlap(d['91'],gt)<.3)).sum()))
        save(cache/f'evidence{p}_{k}.pt',{arm:preds[arm] for arm in arms})
    report={}
    for name,sp in per.items():
        macro={key:mean(t[key] for t in sp.values()) for key in ('a50','a75','miou')}
        macro.update({key:sum(t[key] for t in sp.values()) for key in ('fix','harm','fixed_wrong','fixed_far')})
        macro['gain']=macro['a50']-mean(t['a50'] for t in per['direct'].values())
        if p==1:
            macro['ci']=interval(diffs[name],idx,len(reg),10000)
        print(name,round(macro['gain'],3),round(macro['a75'],3),macro['fix'],macro['harm'],macro['fixed_wrong'])
        report[name]=dict(macro=macro,splits=sp)
    (HERE/f'evidence{p}.json').write_text(json.dumps(report,indent=2))
if __name__=='__main__':
    torch.set_num_threads(3)
    run(0,['direct','majority','strong','quality_veto','quality_vote','cross','pooled','confidence','soft_dice','mass'])
