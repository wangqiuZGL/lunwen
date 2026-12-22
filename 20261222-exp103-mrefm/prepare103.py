"""Local preparation. No network, GPU or optimizer steps."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
import sys,json,hashlib,gc
from pathlib import Path
from types import SimpleNamespace
D=Path(__file__).resolve().parent
R=D.parent
A=R/'20261221-exp96'
S=R/'20261222-exp102-oneref'
T=R.parent/'tmp/exp103'
T.mkdir(parents=True,exist_ok=True)
sys.path[:0]=[str(A/'app'),str(S)]
import torch
from data95 import Corpus,Samples,VAL
from helpers import sha
from model96 import PooledGround,pooled_loss
from init102 import read_pack,apply_backbone,tensor_digest
def read(p):return json.loads(p.read_bytes())
def main():
    torch.set_num_threads(2)
    plan=read(A/'app/protocol96.json')
    assert all(sha(A/'app'/k)==v for k,v in plan['sources'].items())
    c=Corpus(SimpleNamespace(assets=R/'20261218-full90/app',indices=R/'20261220-exp92'))
    assert len(plan['schedules'])==10
    for i,h in enumerate(plan['schedules']):
        spec=c.schedule('pilot',epoch=i,seed=95001)
        assert hashlib.sha256(json.dumps(spec).encode()).hexdigest()==h==read(A/f'result/P/train{i+1}.json')['schedule']
        if i==0:first=spec[:4]
    assert first==[(item['row'],item['q'],True) for item in plan['first_group']]
    images={str(c.train[j]['image_id']) for j in c.fit['pilot']}
    images.update(str(row['image_id']) for k in VAL for row in c.val[k])
    assert len(images)==7446 and {i:c.rgb[int(i)] for i in images}==read(A/'app/images96.json')
    assets=R.parent/'tmp/cpu97'
    b=next(iter(torch.utils.data.DataLoader(Samples(c,assets,spec=first),batch_size=4)))
    assert b['paired'].all() and b['id'].unique().numel()==1 and torch.equal(b['gt'][::2],b['gt'][1::2])
    b['count']=4
    assert list(b['text'])==[item['text'] for item in plan['first_group']]
    del c
    gc.collect()
    print('verified all ten schedules and 7446 image digests in registry',flush=True)
    torch.manual_seed(95001)
    net=PooledGround(assets)
    init=read(S/'smoke.json')
    assert tensor_digest(net.state_dict())==init['trainable_state']
    info=apply_backbone(net,read_pack(),448)
    assert info==init['init'] and tensor_digest(net.state_dict())==init['trainable_state']
    # Freeze the exact initialized tensors for cross-version replay. No interpolation on GPU.
    packed={'backbone':{k:getattr(net.encoder,n) for k,n in net.encoder.names.items()},'trainable':net.state_dict()}
    torch.save(packed,T/'init448.pt')
    del packed
    print('initialized',info,flush=True)
    # Keep only the leaf features in memory, then propagate their gradients one sentence at a time.
    def enc(i):
        layers,words,pad=net.encoder(b['image'][i:i+1],b['text'][i:i+1],b['wh'][i:i+1])
        return [*layers,words,pad]
    with torch.no_grad():f=[torch.cat(u) for u in zip(*(enc(i) for i in range(4)))]
    for v in f[:-1]:v.requires_grad_()
    out=net.readout(f[:3],f[3],f[4],b['wh'])
    loss,terms=pooled_loss(out,b,'P')
    base,_=pooled_loss(out,b,'A')
    assert torch.isfinite(terms).all() and torch.isfinite(loss) and loss>base
    loss.backward()
    for i in range(4):
        xs=enc(i)[:-1]
        assert all(torch.equal(x.detach(),v[i:i+1]) for x,v in zip(xs,f))
        torch.autograd.backward(xs,[v.grad[i:i+1] for v in f[:-1]])
        del xs
    probes=[net.encoder.lora['beit3_encoder_layers_0_self_attn_v_proj_A'].up.weight,
            net.log_scale,net.visu_proj.weight,net.bbox_embed[-1].weight,net.edge.delta.weight]
    assert all(p.grad is not None and p.grad.abs().max()>0 for p in probes)
    norm=torch.nn.utils.clip_grad_norm_(net.parameters(),1,error_if_nonfinite=True)
    stats=dict(checked_schedules=10,image_registry=len(images),decoded_train_images=1,expressions=4,
               seed=95001,optimizer_steps=0,device='cpu',torch=str(torch.__version__),init=info,
               trainable_sha256=init['trainable_state'],file_sha256=sha(T/'init448.pt'),
               full_loss=float(loss.detach()),main_loss=float(base.detach()),terms=terms.tolist(),
               grad_norm=float(norm),nonzero_gradient_paths=len(probes))
    (D/'cpu.json').write_text(json.dumps(stats,indent=2)+'\n')
    print(stats)
if __name__=='__main__':
    if not __debug__:raise RuntimeError('assertions required')
    main()
