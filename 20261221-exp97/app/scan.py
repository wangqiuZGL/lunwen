from data95 import Corpus,Samples,audit,torch,Path,VAL
from types import SimpleNamespace
from backbone95 import Backbone
from helpers import sha
import json,time
cfg=SimpleNamespace(assets=Path('/root/exp92/assets'),indices=Path('/root/exp92'))
images=Path('/root/exp91/images')
base=Path('/root/exp91/assets')
if __name__=='__main__':
    torch.set_num_threads(2)
    c=Corpus(cfg)
    info=audit(c)['pilot']
    print(info)
    rows=c.schedule('pilot',scan=True)
    dl=torch.utils.data.DataLoader(Samples(c,images,spec=rows),batch_size=16,num_workers=6)
    model=Backbone(base).cuda()
    for j,b in enumerate(dl):
        assert b['paired'].all() and b['image'].shape==(16,3,448,448)
        assert (b['id'].reshape(-1,4)==b['id'][::4,None]).all()
        if j==0:
            with torch.autocast('cuda',torch.bfloat16):
                x,t,p=model(b['image'].cuda(),b['text'],b['wh'].cuda())
                y=x[-1].float().abs().mean()+t.float().abs().mean()
            y.backward()
            grad=torch.nn.utils.clip_grad_norm_(model.parameters(),1,error_if_nonfinite=True)
            assert grad>0
            print('backbone backward',float(grad),torch.cuda.max_memory_reserved()/2**30)
    assert j==127
    info['checked_images']=512
    info['checked_code']={f:sha(f) for f in ['data95.py','backbone95.py','helpers.py','geometry95.py','edge95.py','scan.py']}
    Path('scan.json').write_text(json.dumps(info))
    print('scan passed',time.ctime())
