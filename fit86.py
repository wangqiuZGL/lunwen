"""Matched heads on full S outputs; no selection, no fine-tuning of S."""
from train84 import fit,prepare,load,Edge84,clip,iou,torch,Path,json
import hashlib,time
torch.set_num_threads(2)
begin=time.time()
train=load('train.pt')
assert train['scores'].shape==(120624,576) and (train['target'][:,2:]>0).all()
seeds=[84001,84002,84003]
out=Path('results')
out.mkdir(exist_ok=True)
for mode in ['geometry','edge']:
    x=prepare(train,mode,'cuda')
    for seed in seeds:
        path=out/f'{mode}_{seed}.pt'
        assert not path.exists()
        torch.manual_seed(seed)
        model=Edge84().cuda()
        assert sum(p.numel() for p in model.parameters())==3713
        start=time.time()
        losses=fit(model,x,seed,epochs=10)
        assert len(losses)==10
        torch.save(dict(state=model.cpu().state_dict(),seed=seed,mode=mode,losses=losses),path)
        print(mode,seed,losses,round(time.time()-start,2),flush=True)
    del x
print('training complete',time.time()-begin)
@torch.no_grad()
def evaluate(split):
    d=load(split+'.pt')
    assert train['bias']==d['bias'] and train['scale']==d['scale']
    pred={}
    for mode in ['geometry','edge']:
        vx,vb,vt,vwh=prepare(d,mode,'cuda')
        for seed in seeds:
            key=f'{mode}_{seed}'
            model=Edge84()
            model.load_state_dict(load(out/(key+'.pt'))['state'])
            p=model.cuda().eval()(vx,vb)
            c=clip(p,vwh.double()).float()
            assert torch.isfinite(c).all()
            pred[key]=dict(pred=p.cpu(),clipped=c.cpu())
    torch.save(pred,out/(split+'_pred.pt'))
for split in ['val','testA','testB']:evaluate(split)
print('predictions saved',time.time()-begin)
