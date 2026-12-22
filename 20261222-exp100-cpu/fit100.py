"""Fit 6 small heads on the fixed training cache. Never evaluate a validation prediction here."""
from pathlib import Path
from distribution import torch,features,Head,outward,corners,correct
import json,sys,hashlib
D=Path(__file__).resolve().parent
R=D.parent
sys.path.insert(0,str(R/'20261221-exp96/app'))
from data95 import checked,box448,VAL,key
from geometry95 import clip,overlap
APP=R/'20261218-full90/app'
STORE=R.parent/'tmp/exp100-cpu'
SEEDS=(100001,100002,100003)
def sha(path):
    with path.open('rb') as file:
        return hashlib.file_digest(file,'sha256').hexdigest()
def load(p):return torch.load(p,map_location='cpu',weights_only=True)
def read(p):return json.loads(p.read_bytes())
def get_source():
    db=checked(APP/'inputs/instances_nogoogle.json')
    idx=checked(APP/'checks/indices.json')
    rgb=checked(APP/'checks/rgb.json')
    return db,idx,rgb
def training():
    db,idx,rgb=get_source()
    train=db['train']
    subset=set(checked(R/'20261220-exp92/pilot.json')['rows']['pilot'])
    assert subset<=set(idx['train'])
    path=R/'20261221-exp98/result/scan_rows.json'
    assert sha(path)=='8e8c03d0e5fe2286f9371eb2d831ba86c3b288ca440c12ead4b67cd6a73a9d90'
    rows=read(path)['rows']
    src=read(R/'20261222-exp99-review/grad_scan.json')
    assert src['sha']=='a4fa8363005cd5bc08bfedc07d4ae5b99f615ffd00b2265128901d6320344ab5'
    held={db[k][j]['image_id'] for k in idx if k!='train' for j in idx[k]}
    ids={a[0] for a in rows}
    assert len(rows)==2048 and len(ids)==512 and not ids & held
    assert not {rgb[str(i)] for i in ids}&{rgb[str(i)] for i in held}
    files=[]
    truths=[]
    digest=hashlib.sha256()
    for begin in range(0,len(rows),4):
        batch=rows[begin:begin+4]
        im=batch[0][0]
        path=R.parent/'tmp'/src['cache']/f'{im}.pt'
        digest.update(sha(path).encode())
        f=load(path)
        assert f['id']==im and f['sha']==src['sha'] and f['pairs']==[(a[1],a[2]) for a in batch]
        for n,(i,j,q,*_) in enumerate(batch):
            t=train[j]
            assert j in subset and im==i==t['image_id'] and 0<=q<len(t['expressions'])
            assert f['wh'][n].tolist()==[t['width'],t['height']]
            truths.append(box448(t))
        files.append(f)
    def col(k):return torch.cat([f[k] for f in files])
    gt=torch.stack(truths)
    b=col('final')
    wh=col('wh')
    coarse=clip(col('coarse'),wh.double()).float()
    assert (overlap(b,gt)<.5).sum()==118
    assert torch.allclose(correct(b,wh,torch.zeros_like(b)),b,atol=2.e-6)
    geo,dyn=features(b,coarse,wh,col('z').float())
    target=((corners(gt)-corners(b))/outward(b)).clamp(-.2,.2)
    return geo,dyn,target,digest.hexdigest()

def inputs(geo,dyn,arm):
    return torch.cat([geo,dyn if arm=='distribution' else torch.zeros_like(dyn)],2)

def fit(geo,dyn,target,seed,arm):
    x=inputs(geo,dyn,arm)
    torch.manual_seed(seed)
    mu=x.mean((0,1))
    std=x.std((0,1)).clamp_min(.02)
    x=((x-mu)/std).clamp(-5,5)
    model=Head(x.shape[-1])
    opt=torch.optim.AdamW(model.parameters(),lr=.002)
    trace=[]
    rng=torch.Generator().manual_seed(seed)
    for epoch in range(1,21):
        if epoch==16:opt.param_groups[0]['lr']=.0002
        values=[]
        for ix in torch.randperm(len(x),generator=rng).split(64):
            opt.zero_grad(set_to_none=True)
            v=torch.nn.functional.smooth_l1_loss(model(x[ix]),target[ix],beta=.025)
            assert torch.isfinite(v)
            v.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            values.append(v.detach().item())
        trace.append(sum(values)/len(values))
    path=STORE/f'{arm}-{seed}.pt'
    torch.save(dict(net=model.state_dict(),mu=mu,std=std,seed=seed,arm=arm),path)
    return dict(seed=seed,arm=arm,sha256=sha(path),parameters=sum(p.numel() for p in model.parameters()),
                updates=20*32,train_loss=trace)
def main():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    STORE.mkdir(exist_ok=True,parents=True)
    g,d,y,cache=training()
    runs=[]
    for seed in SEEDS:
        for arm in ['geometry','distribution']:
            runs.append(fit(g,d,y,seed,arm))
            print(seed,arm,runs[-1]['train_loss'][-1],flush=True)
    meta=dict(images=512,rows=2048,source='96-P epoch 10 training only',optimizer='AdamW',
              cache_digest=cache,torch_version=str(torch.__version__),runs=runs,
              files={k:sha(D/k) for k in ['PLAN.md','distribution.py','fit100.py']})
    (D/'fit.json').write_text(json.dumps(meta,indent=2)+'\n')
if __name__=='__main__':main()
