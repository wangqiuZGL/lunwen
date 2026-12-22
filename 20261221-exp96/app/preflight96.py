"""Real CPU forward check, head gradients only, no optimizer or training updates."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
from pathlib import Path
import torch,json
from scan import base,images,sha,Samples,SimpleNamespace
from model96 import PooledGround,pooled_loss
from data95 import raw_iou
torch.set_num_threads(1)
read=lambda name:json.loads(Path(name).read_bytes())
plan=read('protocol96.json')
assert all(sha(k)==v for k,v in plan['sources'].items())
assert Path('small.exit').read_text().strip()=='0'
rows=read('train_example.json')
c=SimpleNamespace(train=rows,rgb={int(i):v for i,v in read('images96.json').items()})
spec=[(i,v['q'],True) for i,v in enumerate(plan['first_group'])]
assert rows[0]['category_id']==rows[2]['category_id'] and raw_iou(rows[0]['bbox'],rows[2]['bbox'])<.1
ds=Samples(c,images,spec=spec)
b=next(iter(torch.utils.data.DataLoader(ds,batch_size=4)))
assert b['id'].unique().numel()==1 and torch.equal(b['gt'][::2],b['gt'][1::2])
b['count']=4
torch.manual_seed(95001)
net=PooledGround(base).eval()
print('loaded',sum(p.numel() for p in net.parameters()))
with torch.no_grad():
    feats=[]
    for i in range(4):
        ls,w,pad=net.encoder(b['image'][i:i+1],b['text'][i:i+1],b['wh'][i:i+1])
        feats.append((*ls,w,pad))
        print('encoded',i)
    *ls,w,pad=[torch.cat(ts) for ts in zip(*feats)]
    weight,_,_=net.weights_and_logits(ls,w,pad,b['wh'])
    torch.testing.assert_close(weight.sum(1),torch.ones(4,1))
    old=net.bbox_embed((net.visu_proj(ls[-1])*weight).sum(1)).sigmoid()
    one=net.readout([x[:1] for x in ls],w[:1],pad[:1],b['wh'][:1])
out=net.readout(ls,w,pad,b['wh'])
torch.testing.assert_close(old,out[0][0],rtol=1e-4,atol=2e-5)
torch.testing.assert_close(one[1],out[1][:1],rtol=1e-4,atol=2e-5)
v,aux=pooled_loss(out,b,'P')
main,_=pooled_loss(out,b,'A')
assert torch.isfinite(v) and v>=main
v.backward()
paths=[net.log_scale,net.bias,net.edge.delta.weight,net.bbox_embed[-1].weight,net.visu_proj.weight,net.token.weight,net.proj[0][1].weight]
assert all(p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().max()>0 for p in paths)
result=dict(cpu='pass',optimizer_steps=0,parameters=sum(p.numel() for p in net.parameters()),
            loss=float(v),terms=aux.tolist(),head_gradients=len(paths),
            projection_error=float((old-out[0][0]).abs().max()),first_group_size=len(w),
            files={k:sha(k) for k in ('model96.py','preflight96.py','small96.py','protocol96.json','check_images96.py')})
Path('cpu_pass.json').write_text(json.dumps(result,indent=2))
print(result)
