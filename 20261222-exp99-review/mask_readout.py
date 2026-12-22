"""Fixed, no-fit, one-pass geometry check for real-mask models (clean validation only).
Positive cells within the model's predicted semantic support. No GT or extra description in decision.
"""
from pathlib import Path
import sys,json,torch,numpy as np
D=Path(__file__).resolve().parent
r=D.parent
sys.path.insert(0,str(r/'20261221-exp96/app'))
from data95 import VAL,checked
from geometry95 import overlap,clip
torch.set_num_threads(1)
def readout(z,wh,ref):
    # The direct envelope is diagnostic. The fixed update requires IoU >= .5 and uses the midpoint.
    grid=torch.arange(28)
    a,b=torch.meshgrid(grid,grid,indexing='ij')
    xy=torch.stack((b,a),-1).reshape(1,-1,2)
    s=(448*wh.float()/wh.amax(1,keepdim=True)).round()
    t=(448-s)//2
    cells=xy*16+8
    usable=((cells>=t[:,None])&(cells<(t+s)[:,None])).all(2)
    keep=usable&(z>0)
    exists=keep.any(1)
    lo=torch.where(keep[:,:,None],xy,28).amin(1).float()/28
    hi=(torch.where(keep[:,:,None],xy,-1).amax(1).float()+1)/28
    box=torch.cat(((hi+lo)*.5,hi-lo),dim=1)
    box=clip(torch.where(exists[:,None],box,ref),wh.double()).float()
    agreed=exists & (overlap(box,ref)>=.5)
    fixed=torch.where(agreed[:,None],.5*(ref+box),ref)
    return box, fixed,exists,agreed

def one(tag,rgb):
    grouped={};sums=np.zeros((2566,3,3));stats={}
    for col,k in enumerate(VAL):
        x=torch.load(r/f'20261221-exp98/result/{k}.pt',weights_only=True,map_location='cpu')
        ids=x['id'].tolist()
        ix=[grouped.setdefault(rgb[str(i)],len(grouped)) for i in ids]
        ref=x[tag*3]
        box,fixed,exists,agreed=readout(x['z'+tag],x['wh'],ref)
        bv=overlap(ref,x['gt'])
        mv=overlap(box,x['gt'])
        fv=overlap(fixed,x['gt'])
        def rate(h):return 100*float(h.double().mean())
        def metrics(u):return [rate(u>=.5),rate(u>=.75),rate(u)]
        stats[k]=dict(n=len(ix),positive=int(exists.sum()),agreed=int(agreed.sum()),
            base=metrics(bv),envelope=metrics(mv),fixed=metrics(fv),oracle=metrics(torch.maximum(bv,mv)),
            fixed50=int(((bv<.5)&(fv>=.5)).sum()),hurt50=int(((bv>=.5)&(fv<.5)).sum()),
            mask_only_rescues=int(((bv<.5)&(mv>=.5)).sum()),
            mask_only_harms=int(((bv>=.5)&(mv<.5)).sum()))
        for a,threshold in enumerate((.5,.75)):
            np.add.at(sums[:,col,a],ix,((fv>=threshold).int()-(bv>=threshold).int()).numpy())
        np.add.at(sums[:,col,2],ix,1)
    assert len(grouped)==2566
    rng=np.random.default_rng(99001)
    draws=[]
    for _ in range(50):
        draw=(rng.multinomial(2566,[1/2566]*2566,100)@sums.reshape(2566,-1)).reshape(-1,3,3)
        draws.append(100*(draw[:,:,:2]/draw[:,:,2:]).mean(1))
    macro={n:np.mean([p[n] for p in stats.values()],0).tolist() for n in ['base','envelope','fixed','oracle']}
    ci=np.percentile(np.concatenate(draws),[2.5,97.5],axis=0)
    return dict(splits=stats,macro=macro,ci50=ci[:,0].tolist(),ci75=ci[:,1].tolist())
if __name__=='__main__':
    rgb=checked(r/'20261218-full90/app/checks/rgb.json')
    output={tag:one(tag,rgb) for tag in ['P','R']}
    for tag,s in output.items():print(tag,s['macro'],s['ci50'],s['ci75'])
    (D/'mask_readout.json').write_text(json.dumps(output,indent=2)+'\n')
