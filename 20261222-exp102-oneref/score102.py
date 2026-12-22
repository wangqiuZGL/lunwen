"""Score 96-P or a new run on identical rows. No test data or model selection."""
from pathlib import Path
import sys, json, torch, statistics
D=Path(__file__).resolve().parent
R=D.parent
sys.path.insert(0,str(R/'20261221-exp96/app'))
from geometry95 import overlap
from data95 import VAL,checked
from helpers import sha
def read(p):
    return json.loads(p.read_bytes())
def score(folder,e):
    idx=checked(R/'20261218-full90/app/checks/indices.json')
    keep=read(D/'validation_rgb_disjoint.json')
    ref=R/'20261221-exp96/result/P'
    plan=read(R/'20261221-exp96/app/protocol96.json')
    for i in range(1,e+1):
        assert read(folder/f'train{i}.json')['schedule']==plan['schedules'][i-1]
    pred=torch.load(folder/f'val{e}.pt',map_location='cpu',weights_only=True)
    base=torch.load(ref/f'val{e}.pt',map_location='cpu',weights_only=True)
    scores=read(folder/f'val{e}.json')['splits']
    out={}
    for k in VAL:
        p=pred[k]
        assert all(torch.equal(p[a],base[k][a]) for a in ('row','id','gt'))
        assert p['row'].tolist()==idx[k] and torch.isfinite(p['box']).all()
        clean=set(keep[k])
        mask=torch.tensor([v in clean for v in idx[k]])
        assert mask.sum()==len(clean)==len(keep[k])
        iou=overlap(p['box'],p['gt'])
        def metrics(z):
            return dict(n=len(z),acc50=100*(z>=.5).double().mean().item(),acc75=100*(z>=.75).double().mean().item(),miou=100*z.double().mean().item())
        out[k]=dict(all=metrics(iou),disjoint=metrics(iou[mask]),shared=metrics(iou[~mask]))
        assert all(abs(scores[k][name]-v)<1e-6 for name,v in out[k]['all'].items())
    out['macro_acc50']={name:statistics.mean(out[k][name]['acc50'] for k in VAL) for name in ('all','disjoint','shared')}
    out['predictions_sha256']=sha(folder/f'val{e}.pt')
    return out
if __name__=='__main__':
    if not __debug__:raise RuntimeError('assertions required')
    out={e:score(R/'20261221-exp96/result/P',e) for e in (2,6,10)}
    (D/'baseline.json').write_text(json.dumps(out,indent=2)+'\n')
    print(out[10])
