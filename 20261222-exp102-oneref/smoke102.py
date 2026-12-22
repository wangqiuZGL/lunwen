"""Real 448 train example, CPU only. No optimization or quality estimate."""
import sys, json, torch, argparse, gc
from init102 import D,R,apply_backbone,read_pack,tensor_digest
sys.path.insert(0,str(R/'20261221-exp96/app'))
from model96 import PooledGround,pooled_loss
from data95 import checked,load_image,mask56,box448,geometry
import torch.nn.functional as F
def example():
    img_id=371536
    src=R/'20261218-full90/app'
    pilot=set(checked(R/'20261220-exp92/pilot.json')['rows']['pilot'])
    row=next(t for t in json.loads((R/'20261221-exp98/result/scan_rows.json').read_bytes())['rows'] if t[0]==img_id)
    assert row[1] in pilot
    r=checked(src/'inputs/instances_nogoogle.json')['train'][row[1]]
    assert r['image_id']==img_id
    rgb=checked(src/'checks/rgb.json')
    im=load_image(R.parent/'tmp/cpu97/COCO_train2014_000000371536.jpg',r,rgb[str(img_id)])
    _,nw,nh,l,t=geometry(r)
    grid=torch.arange(28)*16
    def frac(a,size):return ((grid+16).clamp(a,a+size)-grid.clamp(a,a+size))/16
    valid=(frac(t,nh)[:,None]*frac(l,nw)[None,:]).flatten()[None]
    mask=F.avg_pool2d(mask56(r)[None,None],2).flatten(1)
    return dict(image=im[None],text=[r['expressions'][row[2]].lower()],wh=torch.tensor([[r['width'],r['height']]]),
                mask=mask,gt=box448(r)[None],valid=valid,count=0)
def run(control):
    torch.set_num_threads(2)
    torch.manual_seed(95001)
    b=example()
    gc.collect()
    net=PooledGround(R.parent/'tmp/cpu97').train()
    before=tensor_digest(net.state_dict())
    if control:
        init={'source':'96-P original'}
    else:
        expected=json.loads((D/'control.json').read_bytes())
        assert before==expected['trainable_state']
        init=apply_backbone(net,read_pack(),448)
        assert init['changed']>0 and before==tensor_digest(net.state_dict())
    print('initialized',init,flush=True)
    out=net(b['image'],b['text'],b['wh'])
    assert all(torch.isfinite(t).all() for t in (*out[0],out[1],out[2]))
    loss,_=pooled_loss(out,b,'P')
    assert torch.isfinite(loss)
    loss.backward()
    probes={'lora_v0_A':net.encoder.lora['beit3_encoder_layers_0_self_attn_v_proj_A'].up.weight,
            'log_scale':net.log_scale,'visu_proj':net.visu_proj.weight,
            'box':net.bbox_embed[-1].weight,'edge':net.edge.delta.weight}
    assert all(v.grad is not None and torch.isfinite(v.grad).all() and v.grad.abs().max()>0 for v in probes.values())
    assert all(torch.isfinite(v.grad).all() for v in net.parameters() if v.grad is not None)
    assert all(not getattr(net.encoder,name).requires_grad for name in net.encoder.names.values())
    result=dict(init=init,trainable_state=before,optimizer_steps=0,one_train_expression=True,paired_loss=False,
                device='cpu',torch_version=str(torch.__version__),loss=float(loss.detach()),grad_norms={k:v.grad.norm().item() for k,v in probes.items()})
    print(result)
    (D/('control.json' if control else 'smoke.json')).write_text(json.dumps(result,indent=2)+'\n')
if __name__=='__main__':
    if not __debug__:raise ValueError('assertions required')
    p=argparse.ArgumentParser()
    p.add_argument('--control',action='store_true')
    run(p.parse_args().control)
