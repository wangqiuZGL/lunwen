"""Paired validation only. Reuse verified 96-P scores. Never select on test splits."""
from pathlib import Path
import sys,json,argparse,numpy as np,torch
D=Path(__file__).resolve().parent
R=D.parent
A=R/'20261221-exp96'
S=R/'20261222-exp102-oneref'
sys.path[:0]=[str(A/'app'),str(S)]
from compare96 import scores,VAL
from score102 import score
from helpers import sha
def read(p):return json.loads(p.read_bytes())
def paired(a,b,good,rgb):
    by_image={}
    for j,k in enumerate(VAL):
        x,y=a[k],b[k]
        assert all(torch.equal(x[t],y[t]) for t in ('id','row','gt'))
        keep=set(good[k]) if good else None
        for row,i,d in zip(x['row'].tolist(),x['id'].tolist(),(y['hit']-x['hit']).tolist()):
            if keep is not None and row not in keep:continue
            block=by_image.setdefault(rgb[str(i)],np.zeros((3,2)))
            block[j]+=(d,1)
    obs=np.stack(list(by_image.values()))
    def avg(t):return 100*(t[...,0]/t[...,1]).mean(-1)
    rng=np.random.default_rng(95001)
    values=[]
    for _ in range(50):
        values.extend(avg(obs[rng.integers(len(obs),size=(100,len(obs)))].sum(1)))
    return dict(images=len(obs),descriptions=int(obs[:,:,1].sum()),delta=float(avg(obs.sum(0))),
                ci95=np.percentile(values,[2.5,97.5]).tolist())
def compare(folder,e):
    ref=A/'result/P'
    baseline=read(S/'baseline.json')[str(e)]
    assert sha(ref/f'val{e}.pt')==baseline['predictions_sha256']
    arm=score(folder,e)
    first,_=scores(ref,e)
    second,_=scores(folder,e)
    rgb=read(A/'app/images96.json')
    clean=read(S/'validation_rgb_disjoint.json')
    out={}
    for key,subset,n in [('all',None,24554),('disjoint',clean,9287)]:
        entry=paired(first,second,subset,rgb)
        entry['by_split']={k:{m:arm[k][key][m]-baseline[k][key][m] for m in ('acc50','acc75','miou')} for k in VAL}
        entry['acc75_delta']=float(np.mean([z['acc75'] for z in entry['by_split'].values()]))
        assert entry['descriptions']==n and abs(entry['delta']-(arm['macro_acc50'][key]-baseline['macro_acc50'][key]))<1e-6
        out[key]=entry
    return out
def passed(rows):
    z=rows[10]
    return bool(z['disjoint']['delta']>=.50 and z['disjoint']['ci95'][0]>0
                and z['all']['delta']>0 and z['all']['acc75_delta']>=-.20
                and rows[6]['disjoint']['delta']>0
                and min(x['acc50'] for x in z['all']['by_split'].values())>=-.20)
if __name__=='__main__':
    if not __debug__:raise RuntimeError('assertions required')
    p=argparse.ArgumentParser()
    p.add_argument('--folder',type=Path)
    p.add_argument('--through',choices=(2,6,10),type=int,default=10)
    args=p.parse_args()
    test=args.folder is None
    folder=A/'result/P' if test else args.folder
    if not test:
        cp=torch.load(folder/f'model{args.through}.pt',weights_only=True,map_location='cpu')
        assert cp['arm']=='M103' and cp['lock']==sha(R.parent/'tmp/exp103/pins.json') and cp['epoch']==args.through
    rows={e:compare(folder,e) for e in (2,6,10) if e<=args.through}
    report=dict(self_check=test,rows=rows,advance=passed(rows) if args.through==10 else None)
    if test:
        assert all(s['delta']==0 and s['ci95']==[0,0] for z in rows.values() for s in z.values())
        assert not report['advance']
    dst=D/'score_check.json' if test else folder/f'comparison{args.through}.json'
    dst.write_text(json.dumps(report,indent=2)+'\n')
    print(dst.name,report['advance'],rows[args.through]['disjoint']['delta'])
