"""Diagnostic only. Hold fixed the same coarse proposal, substitute 91's cached FP32 response."""
from diagnosis_stats93 import *
from edge84 import Edge84
net=Edge84()
net.load_state_dict(read_weights(root/'base/heads.pt')['states']['edge84001']['state'])
net.eval()
out={}
with torch.no_grad():
    for k in VAL:
        p=root/('diagnosis_'+k+'.pt')
        for i in range(210):
            if p.exists():break
            if (root/'diagnose.exit').exists():raise RuntimeError('missing data')
            time.sleep(2)
        d=read_weights(p)
        c=read_weights(root/('base/select_'+k+'.pt'))['cache']
        assert torch.equal(c['row'],d['row'])
        out[k]={}
        def refine(coarse):
            return torch.cat([net.refine(d[coarse][ix],c['wh'][ix],c['scores'][ix],c['scale'],c['bias'])
                              for ix in torch.arange(len(d['row'])).split(512)])
        assert float((refine('oldcoarse')-d['original']).abs().max())<1e-4
        gt=d['gt']
        for name,box in [('91',d['original']),('F',d['F']),('old_map_F_box',refine('F_coarse')),
                         ('old_map_base_box',refine('base_coarse'))]:
            z=overlap(box,gt)
            out[k][name]=dict(acc=100*(z>=.5).double().mean().item(),
                              acc75=100*(z>=.75).double().mean().item(),miou=100*z.double().mean().item())
        save(root/'diagnosis_edge.json',out)
        print(k,out[k])
print('OK')
