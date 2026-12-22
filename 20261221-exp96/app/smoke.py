from scan import *
from model95 import Ground,loss,overlap
import random
def batch(b):
    m=int(b['paired'].sum())
    assert m%4==0 and b['paired'][:m].all()
    if m:
        assert (b['id'][:m].view(-1,4)==b['id'][:m:4,None]).all()
        gt=b['gt'][:m]
        assert torch.equal(gt[::2],gt[1::2]) and (overlap(gt[::4],gt[2::4])<.101).all()
    return dict(image=b['image'].cuda(non_blocking=True),text=b['text'],count=m,
                **{k:b[k].cuda(non_blocking=True) for k in ('mask','gt','valid','wh')})
def check():
    assert Path('scan.exit').read_text().strip()=='0'
    info=json.loads(Path('scan.json').read_bytes())
    assert all(sha(k)==v for k,v in info['checked_code'].items())
    return info
def build():
    torch.manual_seed(95001)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=True
    return Ground(base).cuda()
if __name__=='__main__':
    info=check()
    c=Corpus(cfg)
    model=build()
    ds=Samples(c,images,spec=c.schedule('pilot',seed=95001))
    loader=torch.utils.data.DataLoader(ds,batch_size=16,num_workers=3)
    for i,b in enumerate(loader):
        b=batch(b)
        with torch.autocast('cuda',torch.bfloat16):
            out=model(b['image'],b['text'],b['wh'])
        losses={a:loss(out,b,a) for a in 'ABC'}
        v,stats=losses['C']
        assert torch.isfinite(v)
        v.backward()
        grad=torch.nn.utils.clip_grad_norm_(model.parameters(),1,error_if_nonfinite=True)
        print(i,b['count'],[float(v[0]) for v in losses.values()],stats.tolist(),grad.item(),torch.cuda.max_memory_reserved()/2**30)
        for p in (model.encoder.lora['beit3_encoder_layers_0_self_attn_v_proj_A'].up.weight,model.edge.delta.weight,model.log_scale,model.box[-1].weight):
            assert p.grad.abs().sum()>0
        model.zero_grad(set_to_none=True)
        if i==1:break
    print('PASS')
    Path('smoke.json').write_text(json.dumps({k:sha(k) for k in ('model95.py','smoke.py')}))
