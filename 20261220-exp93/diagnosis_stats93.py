"""CPU summary of post hoc diagnostic outputs, no changes to models or manifests."""
from pathlib import Path
import json,sys,time,statistics
from collections import defaultdict
import torch
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root/'app93'))
from data93 import VAL,checked
from frozen91 import read_weights
from geometry93 import overlap
from evaluate93 import wrong
from engine93 import save

torch.set_num_threads(3)
def stats(rows):
    if not rows:return {'n':0}
    j=torch.tensor([r['j'] for r in rows],dtype=torch.double)
    w=torch.tensor([r['w'] for r in rows],dtype=torch.double)
    a,b,c,d=j.T
    return dict(n=len(rows),unique_q=len({(p['row'],p['query']) for p in rows}),
                unique_images=len({p['image'] for p in rows}),avg_p=float(w.mean()),
                pdom=int((w>=.6).sum()),vdom=int((w<=.4).sum()),J=j.mean(0).tolist(),
                p_ok=int((b>=.5).sum()),v_ok=int((c>=.5).sum()),
                neither=int(((b<.5)&(c<.5)).sum()),both=int(((b>=.5)&(c>=.5)).sum()),
                v_hurts=int((c<a).sum()),p_hurts=int((b<a).sum()))

def train(k):
    batches=[json.loads(line) for ep in [1,2] for line in (root/f'pilot-{k}/epoch{ep}.jsonl').read_text().splitlines()]
    pairs=[r for z in batches for r in z['pairs']]
    d={name:stats([r for r in pairs if low<=r['j'][0]<high]) for name,low,high in
       [('all',0,2),('miss',0,.5),('far',0,.3),('zero',0,1e-7),('already_hit',.5,2)]}
    d.update(steps_with_misses=sum(any(r['j'][0]<.5 for r in z['pairs']) for z in batches),
             single_pair_steps=sum(len(z['pairs'])==1 for z in batches))
    return d

def split(k,rows,d):
    gt=d['gt']
    n=len(gt)
    assert len(rows)==n
    by_id=defaultdict(list)
    for i,r in enumerate(rows):
        by_id[r['image_id']].append(i)
    categories=torch.tensor([r['category_id'] for r in rows])
    mask=wrong(d['oldcoarse'],gt,by_id)
    same=wrong(d['oldcoarse'],gt,by_id,categories)
    old=overlap(d['original'],gt)
    base=overlap(d['base'],gt)
    f=overlap(d['F'],gt)
    r={}
    for name,b in d.items():
        if b.ndim!=2 or b.shape[1]!=4 or name=='gt':continue
        s=overlap(b,gt)
        ok=s>=.5
        r[name]=dict(acc=100*ok.double().mean().item(),acc75=100*(s>=.75).double().mean().item(),
                    miou=100*s.double().mean().item(),fix=int(((base<.5)&ok).sum()),
                    harm=int(((base>=.5)&~ok).sum()),wrong_fixed=int((mask&ok&(old<.5)).sum()),
                    same_fixed=int((same&ok&(old<.5)).sum()),same_wrong=int(wrong(b,gt,by_id,categories).sum()))
    h0,hf,hl=d['heat0'],d['heatF'],d['heatL']
    img=torch.arange(24,dtype=torch.float)/24+1/48
    gx,gy=torch.meshgrid(img,img,indexing='xy')
    grid=torch.stack([gx.flatten(),gy.flatten()],-1)
    inside=(abs(grid[None]-gt[:,None,:2])<=gt[:,None,2:]/2).all(2)
    def heat(m):
        out={'n':int(m.sum())}
        for name,h in [('base',h0),('F',hf),('LoRA',hl)]:
            p=h[m]
            tv=(h0[m]-p).abs().sum(1)/2
            out[name]=dict(peak_in=int(inside[m].gather(1,p.argmax(1)[:,None]).sum()),
                mass=(inside[m]*p).sum(1).mean().item(),
                tv_median=float(tv.median()),tv_mean=float(tv.mean()),
                max_changed=int((h0[m].argmax(1)!=p.argmax(1)).sum()),
                gain_peak=int((inside[m].gather(1,p.argmax(1)[:,None])&
                           ~inside[m].gather(1,h0[m].argmax(1)[:,None])).sum()))
        return out
    return dict(metrics=r,n=n,same=heat(same),all=heat(torch.ones(n,dtype=torch.bool)),
        reproducibility=float((d['F']-d['F_recorded']).abs().max()),
        F_replay_flip=int(((f>=.5)!=(overlap(d['F_recorded'],gt)>=.5)).sum()))

if __name__=='__main__':
    out=dict(train={k:train(k) for k in 'BFE'},val={})
    print('F training',out['train']['F'],flush=True)
    save(root/'diagnosis_summary.json',out)
    a=Path('/root/exp92/assets')
    db=checked(a/'inputs/instances_nogoogle.json')
    ids=checked(a/'checks/indices.json')
    for k in VAL:
        p=root/('diagnosis_'+k+'.pt')
        for step in range(210):
            if p.exists():break
            if (root/'diagnose.exit').exists():raise RuntimeError('missing data')
            time.sleep(2)
        d=read_weights(p)
        assert d['row'].tolist()==ids[k]
        rows=[db[k][j] for j in ids[k]]
        out['val'][k]=split(k,rows,d)
        save(root/'diagnosis_summary.json',out)
        print(k,'done',flush=True)
    assert sum(v['same']['n'] for v in out['val'].values())==991
    print('OK')
