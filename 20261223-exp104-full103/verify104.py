"""Offline validation only. Without --epoch, run a regression test using 103, never 104."""
import argparse,json,statistics
import torch
from data104 import D,T,VAL,sha,read,source
from data95 import box448
from geometry95 import overlap

def metrics(z):
    return dict(n=len(z),acc50=100*(z>=.5).double().mean().item(),
                acc75=100*(z>=.75).double().mean().item(),miou=100*z.double().mean().item())

def check(c,folder,e,keep):
    plan=read(D/'plan.json')
    paths=[folder/f'val{e}.{ext}' for ext in ('pt','json')]
    if folder==D/'F104':
        assert read(folder/f'validation{e}.json')=={p.name:sha(p) for p in paths}
        rec=read(folder/f'epoch{e:02d}.json')
        assert rec['lock']==sha(D/'lock.json')
        assert rec['stats']==read(folder/f'train{e}.json')
        assert rec['stats']['step']==e*3554 and rec['stats']['schedule']==plan['schedules'][e-1]
    pred=torch.load(paths[0],weights_only=True,map_location='cpu')
    logged=read(paths[1])
    assert set(pred)==set(VAL)==set(logged['splits'])
    table={}
    for k in VAL:
        p=pred[k]
        n=len(c.idx[k])
        assert n==plan['val_sizes'][k]==logged['splits'][k]['n']
        assert p['row'].tolist()==c.idx[k] and p['id'].tolist()==[r['image_id'] for r in c.val[k]]
        gt=torch.stack([box448(r) for r in c.val[k]])
        assert p['box'].shape==gt.shape==(n,4) and torch.equal(gt,p['gt'])
        assert torch.isfinite(p['box']).all()
        iou=overlap(p['box'],gt)
        good=set(keep[k])
        mask=torch.tensor([i in good for i in c.idx[k]])
        assert int(mask.sum())==len(good)==len(keep[k])
        table[k]=dict(all=metrics(iou),disjoint=metrics(iou[mask]))
        for key,value in table[k]['all'].items():
            assert abs(value-logged['splits'][k][key])<1e-6
    macro={}
    for scope,n in [('all',24554),('disjoint',9287)]:
        assert sum(table[k][scope]['n'] for k in VAL)==n
        macro[scope]={key:statistics.mean(table[k][scope][key] for k in VAL)
                      for key in ('acc50','acc75','miou')}
    for key,v in macro['all'].items():
        assert abs(v-logged['macro'][key])<1e-6
    return dict(run=folder.name,epoch=e,sha256=sha(paths[0]),splits=table,macro=macro)

if __name__=='__main__':
    if not __debug__:raise RuntimeError('assertions required')
    parser=argparse.ArgumentParser()
    parser.add_argument('--epoch',choices=(2,6,10),type=int)
    e=parser.parse_args().epoch
    torch.set_num_threads(2)
    keep=D.parent/'20261222-exp102-oneref/validation_rgb_disjoint.json'
    assert sha(keep)=='cbb1cd4161978d1363438a9aeaf06cca36ce876eaad936492c36b00e83d4f854'
    folder=D/'F104' if e else D.parent/'20261222-exp103-mrefm/M103'
    c=source()
    for j in ([e] if e else [2,6,10]):
        report=check(c,folder,j,read(keep))
        if e:
            (folder/f'checked{j}.json').write_text(json.dumps(report,indent=2))
        else:
            ref=read(folder.parent/'scores.json')[str(j)]
            for scope in report['macro']:
                assert abs(report['macro'][scope]['acc50']-ref['macro_acc50'][scope])<1e-6
        print(folder.name,j,report['macro'])
