"""Train cache only. Compare tensor-core math against FP32 on first batch, same setting for both arms."""
import sys,time,torch,json
from pathlib import Path
assert sys.argv[1]=='train'
source=Path('extract86.py').read_text(encoding='utf-8-sig')
s=source[:source.index('for split in sys.argv')]
s=s.replace('        p=forward(image.to(\'cuda\'),text).cpu()',"""        image=image.to('cuda')
        if step==0:
            torch.backends.cuda.matmul.allow_tf32=False
            p32=forward(image,text).cpu()
            s32=buf['s'].cpu()
            torch.cuda.reset_peak_memory_stats()
            stats=[]
            for use in (False,True):
                torch.backends.cuda.matmul.allow_tf32=use
                torch.cuda.synchronize()
                mark=time.time()
                p=forward(image,text).cpu()
                elapsed=time.time()-mark
                delta=(p32-p).abs()
                sd=(s32-buf['s'].cpu()).abs()
                stats.append(dict(tf32=use,seconds=elapsed,box_max=delta.max().item(),box_mean=delta.mean().item(),map_mean=sd.mean().item(),peak_GiB=torch.cuda.max_memory_allocated()/2**30))
            good=stats[1]['seconds']<.95*stats[0]['seconds'] and stats[1]['box_max']<.01 and stats[1]['box_mean']<.0005 and stats[1]['map_mean']<.002
            torch.backends.cuda.matmul.allow_tf32=good
            print('cache precision',stats,'tf32',good,flush=True)
            Path('precision.json').write_text(json.dumps(dict(stats=stats,tf32=good,batch=batch)))
        p=forward(image,text).cpu()""")
exec(compile(s,'extract86.py','exec'))
run('train')
