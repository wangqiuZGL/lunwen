"""Optional first-use pixel and train-mask verification, no model or accelerator."""
import argparse,hashlib
from pathlib import Path
import multiprocessing as mp
from PIL import Image
import torch
from data92 import Plan,VAL,mask48
from frozen91 import require

def image_record(spec):
    path,digest=spec
    with Image.open(path) as f:
        img=f.convert('RGB')
    require(hashlib.sha256(str(img.size).encode()+img.tobytes()).hexdigest()==digest,'image changed '+str(path))
    return 1

def mask_record(r):
    y=mask48(r)
    require(bool(y.sum()>0 and y.max()<=1 and y.min()>=0),'mask projection')
    return 1

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--assets',type=Path,required=True)
    p.add_argument('--indices',type=Path,required=True)
    p.add_argument('--images',type=Path,required=True)
    args=p.parse_args()
    torch.set_num_threads(1)
    plan=Plan(args.assets,args.indices)
    images={r['image_id'] for k in VAL for r in plan.val[k]}
    images.update(plan.rows[j]['image_id'] for j in plan.fit+plan.cal)
    with mp.Pool(5) as workers:
        records=[(args.images/('COCO_train2014_%012d.jpg'%i),plan.rgb[i]) for i in sorted(images)]
        print('pixel digests',sum(workers.imap_unordered(image_record,records,chunksize=32)),flush=True)
        objs=[plan.rows[j] for m in plan.objects.values() for j in m.values()]
        print('projected masks',sum(workers.imap_unordered(mask_record,objs,chunksize=32)),flush=True)
if __name__=='__main__':
    main()
