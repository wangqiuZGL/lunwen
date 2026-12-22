"""Post hoc validation-only intervention, no gradients or optimization."""
import sys, time, json
from pathlib import Path
from types import SimpleNamespace
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root/'app93'))
from engine93 import *
from geometry93 import overlap
from evaluate93 import wrong
from collections import defaultdict

@torch.inference_mode()
def main():
    a=SimpleNamespace(assets=Path('/root/exp92/assets'),indices=Path('/root/exp92'),base=root/'base',
       spm=Path('/root/exp91/assets/beit3.spm'),images=Path('/root/exp91/images'),
       precision='bf16',micro=16,workers=4,seed=93001,mode='diagnose',stage='pilot')
    start=time.time()
    anchor,c=setup(a)
    anchor.eval()
    f=Net(a.base,a.spm).cuda().eval()
    state=read_weights(root/'pilot-F/latest.pt')
    assert state['epoch']==2 and state['identity']['protocol']==protocol(a)
    f.restore(state['delta'])
    bias=getattr(f,f.names['auxiliary78.bias'])
    scale=getattr(f,f.names['auxiliary78.log_scale']).exp()
    captured=[]
    f.fusion.register_forward_hook(lambda m,args,out:captured.append(out))
    old=read_weights(root/'pilot-F/val2.pt')['pred']
    for k in VAL:
        r=reference(a,c,k)
        ds=Samples(c,a.images,split=k)
        buf=defaultdict(list)
        print(k,'start',round(time.time()-start),flush=True)
        for j,b in enumerate(loader(a,ds,16)):
            x=move(b)
            u=forward(a,anchor,x)
            t=forward(a,f,x)
            ds1,dv=captured.pop()
            s0,v0=u['spatial'],u['v']
            s1,v1=t['spatial'],t['v']
            sl,vl=s1-ds1.float()*scale,v1-dv.float()
            buf['row'].append(b['row'])
            buf['base'].append(u['box'].cpu())
            buf['F'].append(t['box'].cpu())
            buf['base_coarse'].append(u['coarse'].cpu())
            buf['F_coarse'].append(t['coarse'].cpu())
            buf['heat0'].append(u['p'].cpu())
            buf['heatF'].append(t['p'].cpu())
            buf['heatL'].append(sl.softmax(1).cpu())
            for name,s,v in [('F_space_base_value',s1,v0),('base_space_F_value',s0,v1),
                             ('LoRA_only',sl,vl),('F_no_space_residual',sl,v1),('F_no_value_residual',s1,vl)]:
                box=f.regressor(s.softmax(1),v)
                buf[name].append(f.edge.refine(box,x['wh'],s,torch.ones_like(scale),bias).cpu())
            if j%150==0:
                print(k,j,len(ds),round(time.time()-start),flush=True)
        d={key:torch.cat(val) for key,val in buf.items()}
        assert torch.equal(d['row'],r['row']) and torch.equal(d['row'],old[k]['row'])
        d['gt']=r['gt']
        d['original']=r['box']
        d['oldcoarse']=r['coarse']
        d['F_recorded']=old[k]['box']
        print('max diff',float((d['F_recorded']-d['F']).abs().max()),flush=True)
        save(root/('diagnosis_'+k+'.pt'),d)
        print(k,{n:round(100*(overlap(v,r['gt'])>=.5).double().mean().item(),4) for n,v in d.items() if v.ndim==2 and v.shape[1]==4},flush=True)
    print('done seconds',time.time()-start)
if __name__=='__main__':
    main()
