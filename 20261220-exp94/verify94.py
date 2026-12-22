"""Evaluate locked rules and retain paired results for a reproducible CPU recheck."""
from evidence94 import *
if __name__=='__main__':
    torch.set_num_threads(3)
    run(1,['direct','confidence','strong'])
    rgb=checked(cfg.assets/'checks/rgb.json')
    reg={}
    ix={}
    diffs=defaultdict(dict)
    results={}
    for k in VAL:
        d=assemble(k,2,True)
        base=overlap(d['91'],d['gt'])
        ix[k]=[reg.setdefault(rgb[str(i)],len(reg)) for i in d['id'].tolist()]
        pair=[read_weights(cache/f'evidence{p}_{k}.pt') for p in [0,1]]
        packed={key:d[key] for key in ('id','row','91','368','448','gt')}
        groups=defaultdict(list)
        for i,im in enumerate(d['id'].tolist()):groups[im].append(i)
        w=wrong(d['coarse91'],d['gt'],groups)
        before=wrong(d['91'],d['gt'],groups)
        results[k]={}
        for arm in ['direct','confidence','strong']:
            t=torch.cat([p[arm] for p in pair])
            packed[arm]=t
            if arm=='direct':assert torch.equal(t,d['91'])
            iou=overlap(t,d['gt'])
            delta=(iou>=.5).int()-(base>=.5).int()
            diffs[arm][k]=delta
            results[k][arm]=dict(n=len(t),a50=100*float((iou>=.5).double().mean()),
                a75=100*float((iou>=.75).double().mean()),miou=100*float(iou.double().mean()),
                fixed=int((delta==1).sum()),broken=int((delta==-1).sum()),
                changed=int(((t-d['91']).abs().amax(1)>0).sum()),wrong0=int(w.sum()),
                wrong_fixed=int((w&(delta==1)).sum()),wrong_added=int((~before&wrong(t,d['gt'],groups)).sum()))
        save(HERE/f'verified_{k}.pt',packed)
    assert len(reg)==2566
    macro={}
    for arm in ['direct','confidence','strong']:
        m={}
        for field in results[VAL[0]][arm]:
            m[field]=(mean if field in ('a50','a75','miou') else sum)(x[arm][field] for x in results.values())
        if arm!='direct':
            m.update(ci=interval(diffs[arm],ix,len(reg),10000),gain=m['a50']-macro['direct']['a50'])
        macro[arm]=m
        print(arm,m,flush=True)
    (HERE/'verified94.json').write_text(json.dumps(dict(macro=macro,splits=results),indent=2))
