"""CPU inference check only. Run in /root/exp87. Does not modify model code or save predictions."""
import sys, json, os, tempfile, hashlib
from pathlib import Path
os.environ['CUDA_VISIBLE_DEVICES']=''
import numpy as np
import torch
from unittest.mock import patch
root=Path.cwd()
here=root/'mixed87'
sys.path.insert(0,str(here))
from data87 import read,name,require
from runtime_state78 import file_sha
weights=root/'assets/beit3_base_indomain_patch16_224.pth'
require(file_sha(weights)=='6bd34b5c94c5eb8f887756db0ac6c65e0a8ecc8d55fb08e3099e8f55838c1818','init digest')
cache=root/'checks/map'
if sys.argv[1]=='pack':
    cache.mkdir(exist_ok=True)
    tensors=torch.load(weights,map_location='cpu',weights_only=False)['model']
    index={}
    for i,(k,t) in enumerate(tensors.items()):
        index[k]=str(i)+'.npy'
        np.save(cache/index[k],t.numpy(),allow_pickle=False)
    (cache/'keys.json').write_text(json.dumps(index))
    print('tensors',len(index))
elif sys.argv[1]=='fixture':
    db=read(here/'inputs/instances_nogoogle.json')
    plan=json.loads((root/'checks/pixels/indices.json').read_text())
    r=db['train'][plan['train'][0]]
    (root/'checks/fixture.json').write_text(json.dumps(r))
else:
    import model87
    from pipeline87 import Mixed87,collate
    from edge84 import Edge84
    torch.set_num_threads(1)
    keys=json.loads((cache/'keys.json').read_text())
    original=torch.load
    def via_map(path,*args,**kw):
        if isinstance(path,(str,Path)) and Path(path)==weights:
            return {'model':{k:torch.from_numpy(np.load(cache/v,mmap_mode='c',allow_pickle=False)) for k,v in keys.items()}}
        return original(path,*args,**kw)
    paths=dict(config=here/'config.json',init=weights,spm=root/'assets/beit3.spm')
    with patch.object(torch,'load',via_map):
        rt=model87.build_runtime(paths,root/'assets/OneRef-master',87001,'S')
    print('initial backbone sha',rt['initial_backbone_sha'])
    require(rt['initial_backbone_sha']=='b50f91649166cf70c2d4436e700b71199fe6c3474aec191726bc126cb19bd2e5','initialization')
    from datasets import make_transforms
    model=rt['model'].eval().requires_grad_(False)
    db={'train':[json.loads((root/'checks/fixture.json').read_text())]}
    data=Mixed87(db,'train',[(0,0)],root/'images',make_transforms(rt['args'],'val'),'mask')
    im,text,t,m,wh,*_=collate([data[0]])
    aux=model.auxiliary78
    old=aux.pool_weights
    buf={}
    def capture(s):
        buf['s']=s
        return old(s)
    aux.pool_weights=capture
    with torch.inference_mode():
        out=model(im.tensors,im.mask,text)[0]
        refined=Edge84().eval().refine(out,wh,buf['s'],aux.positive_scale(),aux.bias)
        require(out.shape==refined.shape==(1,4) and buf['s'].shape==(1,576) and torch.isfinite(refined).all(),'shape/finite')
    print('CPU inference passed: 1 train image, 576 responses, 4 box coordinates, no optimization')

