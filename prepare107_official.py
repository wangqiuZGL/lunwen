"""Stage fixed official-eight inputs without scoring or selecting the model."""
import gzip
import hashlib
import json
from pathlib import Path

import torch

from prepare107 import LOGS, OUT, ROOT

SPLITS = ('val_refcoco_unc','testA_refcoco_unc','testB_refcoco_unc','val_refcocoplus_unc',
          'testA_refcocoplus_unc','testB_refcocoplus_unc','val_refcocog_umd','test_refcocog_umd')


def main():
    torch.set_num_threads(2)
    package = OUT/'official'
    package.mkdir(exist_ok=True)
    lock = json.loads((OUT/'split_lock.json').read_bytes())
    official = LOGS/'20261224-official-baselines'
    earlier = LOGS/'20261223-exp105-91-oneref/full105_S'
    annotations,rgb = [
        json.loads(p.read_bytes()) for p in
        (ROOT/'tmp/instances_nogoogle.json',ROOT/'tmp/exp103/data/checks/rgb.json')
        if hashlib.sha256(p.read_bytes()).hexdigest()==lock['source_sha256'][p.name]
    ]
    training = {rgb[str(annotations['train'][i]['image_id'])] for i in lock['rows_train']}
    images,out = {},{}
    for split in SPLITS:
        rows = annotations[split]
        one = torch.load(official/'one_results'/f'{split}.pt',weights_only=True,map_location='cpu')
        iv = torch.load(official/'iv_results'/f'{split}.pt',weights_only=True,map_location='cpu')
        own = torch.load(earlier/f'official_{split}.pt',weights_only=True,map_location='cpu')
        assert torch.equal(one['row'],torch.arange(len(rows))) and torch.equal(one['row'],own['cache']['row'])
        assert not one['query'].any() and len(iv['pred'])==len(rows)
        wh = torch.tensor([(r['width'],r['height']) for r in rows],dtype=torch.float64)
        torch.testing.assert_close(wh,one['wh'].double())
        torch.testing.assert_close(one['target'],own['cache']['target'],atol=1e-6,rtol=0)
        gt = torch.tensor([r['bbox'] for r in rows],dtype=torch.float64)
        gt[:,2:] += gt[:,:2]
        gt = torch.minimum(gt.clamp(min=0),(wh-1).repeat(1,2))
        torch.testing.assert_close(iv['gt'].double(),gt*320/wh.repeat(1,2),atol=3e-5,rtol=0)
        instance_boxes = (iv['pred'].double()*wh.repeat(1,2)/320).tolist()
        group = []
        for j,rec in enumerate(rows):
            assert len(rec['expressions'])==1
            image = str(rec['image_id'])
            assert rgb[image] not in training
            images[image] = [rec['width'],rec['height'],rgb[image]]
            keys = ('image_id','width','height','bbox','expressions')
            group.append(dict({k:rec[k] for k in keys},row=j,q=0,
                              reference=one['pred'][j].tolist(),reference_gt=one['target'][j].tolist(),
                              old105=own['predictions']['edge84001'][j].tolist(),instancevg=instance_boxes[j]))
        out[split] = group
    payload = gzip.compress(json.dumps(out,separators=(',',':')).encode(),compresslevel=5,mtime=0)
    (package/'records.json.gz').write_bytes(payload)
    (package/'images.json').write_text(json.dumps(images,separators=(',',':')),encoding='utf-8')
    print({k:len(v) for k,v in out.items()},'images',len(images),flush=True)


if __name__ == '__main__':
    main()
