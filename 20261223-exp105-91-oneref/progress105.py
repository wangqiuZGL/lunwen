"""Offline per-epoch coarse validation comparison. No change to training or selection."""
from pathlib import Path
from datetime import datetime, timedelta, timezone
import sys,json,statistics
D=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_bytes())
def main(path):
    archive=D/'reference91.json'
    ref=read(archive if archive.exists() else D.parent/'20261218-full91/completed/history.json')
    hist=read(path)
    assert 0<len(hist)<=len(ref)==30
    print("stage epoch 105 91 difference")
    for x,y in zip(hist,ref):
        assert all(x[k]==y[k] for k in ('stage','epoch','updates','lr'))
        assert set(x['val'])==set(y['val'])=={'val_refcoco_unc','val_refcocoplus_unc','val_refcocog_umd'}
        assert all(x['val'][k]['n']==y['val'][k]['n'] for k in x['val'])
        for item in (x,y):
            assert abs(sum(v['acc50'] for v in item['val'].values())/3-item['score'])<1e-7
        print(x['stage'],x['epoch'],*[round(n,4) for n in (x['score'],y['score'],x['score']-y['score'])])
    for stage in ('warm','full'):
        entries=[x for x in hist if x['stage']==stage]
        if entries:
            best=max(entries,key=lambda x:x['score'])
            print('best',stage,best['epoch'],best['score'])
    print('Remaining coarse training time at 91 speed, excluding ongoing epoch progress and refinement',timedelta(seconds=int(sum(x['seconds'] for x in ref[len(hist):]))))
if __name__=='__main__':
    if not __debug__:raise RuntimeError()
    main(Path(sys.argv[1]) if len(sys.argv)>1 else D/'full105_S/history.json')
