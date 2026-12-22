"""Local forward parity with the original validation cache. No optimizer or fit."""
from pathlib import Path
import json,torch
from PIL import Image
import numpy as np
from frozen91 import Frozen91,read_weights,require,SEEDS
L=Path(__file__).resolve().parents[2]
A=L/'20261218-full90/app'
C=L/'20261218-full91/completed'
SP=L/'20261208-replication74/runtime/assets/beit3.spm'
IMG=L/'20261206-author-error45/images'

def replay():
    torch.set_num_threads(4)
    db=json.loads((A/'inputs/instances_nogoogle.json').read_bytes())
    encoder=Frozen91(C,SP)
    from data92 import load_image,box384
    rgb=json.loads((A/'checks/rgb.json').read_bytes())
    batch=None
    for key in ['val_refcoco_unc','val_refcocoplus_unc','val_refcocog_umd']:
        pack=read_weights(C/('select_'+key+'.pt'))
        d=pack['cache']
        idx=[]
        photos=[]
        texts=[]
        for i,j in enumerate(d['row'].tolist()):
            r=db[key][j]
            path=IMG/('COCO_train2014_%012d.jpg'%r['image_id'])
            if not path.is_file() or r['image_id'] in [a[0] for a in photos]:
                continue
            photos.append((r['image_id'],load_image(path,r,rgb[str(r['image_id'])])))
            texts.append(r['expressions'][0])
            require(torch.allclose(box384(r),d['target'][i],atol=1e-6),'target transform')
            idx.append(i)
            if len(idx)==4: break
        require(len(idx)>=1,'missing local replay examples')
        out=encoder(torch.stack([x[1] for x in photos]),texts,d['wh'][idx],SEEDS)
        diffs=[(out['coarse']-d['pred'][idx]).abs().max().item(),(out['scores']-d['scores'][idx]).abs().max().item()]
        diffs.extend((out['base'][s]-pack['predictions']['edge'+str(s)][idx]).abs().max().item() for s in SEEDS)
        print(key,idx,'max abs coarse, scores and edges',diffs,flush=True)
        require(max(diffs)<1e-4,'91 parity')
        batch=out
    return batch
if __name__=='__main__':
    replay()
