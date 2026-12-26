"""Verify saved per-row IoU, then summarize the fixed fourth epoch."""
import gzip
import json
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
OUT = HERE/'final'
PACK = HERE.parents[1]/'tmp/exp107/records.json.gz'


def iou(prediction, wh, truth):
    limit = np.tile(wh-1,(1,2))
    scaled = np.round(384*wh/wh.max(1,keepdims=True))
    offset = np.tile((384-scaled)//2,(1,2))
    corners = np.c_[prediction[:,:2]-prediction[:,2:]/2,prediction[:,:2]+prediction[:,2:]/2]
    a = np.clip((384*corners-offset)/np.tile(scaled/wh,(1,2)),0,limit)
    b = np.clip(np.c_[truth[:,:2],truth[:,:2]+truth[:,2:]],0,limit)
    intersection = np.c_[np.maximum(a[:,:2],b[:,:2]),np.minimum(a[:,2:],b[:,2:])]

    def area(box):
        return np.maximum(box[:,2:]-box[:,:2],0).prod(1)

    overlap = area(intersection)
    return overlap / np.maximum(area(a)+area(b)-overlap,1e-8)


def main():
    raw = json.loads(gzip.decompress(PACK.read_bytes()))
    history = json.loads((OUT/'history.json').read_bytes())
    assert [block['epoch'] for block in history]==[1,2,3,4]
    for block in history:
        epoch = block['epoch']
        print('Epoch',epoch)
        metrics = []
        for split, logged in block['val'].items():
            records = raw[split]
            result = torch.load(OUT/f'e{epoch}_{split}.pt',weights_only=True,map_location='cpu')
            assert result['row'].tolist()==[a['row'] for a in records]
            assert result['image'].tolist()==[a['image_id'] for a in records]
            size = np.asarray([(r['width'],r['height']) for r in records],dtype=np.float64)
            target = np.asarray([r['bbox'] for r in records],dtype=np.float64)
            native = np.asarray([r['reference'] for r in records],dtype=np.float64)
            old = np.asarray([r['old105'] for r in records],dtype=np.float64)
            predicted = result['box'].numpy().astype(np.float64)
            checked = np.stack([iou(x,size,target) for x in (native,old,predicted)],1)
            np.testing.assert_allclose(result['iou'].numpy(),checked,atol=1e-9,rtol=0)
            h = checked>=.5
            n = len(h)
            rescued = int((h[:,2]&~h[:,0]).sum())
            damaged = int((~h[:,2]&h[:,0]).sum())
            assert [n,*h.sum(0),rescued,damaged]==[
                logged[k] for k in ('n','native','old105','exp107','rescued','damaged')]
            acc = h.mean(0)*100
            metrics.append(acc)
            print(split,n,*[round(x,4) for x in acc],
                  'rescued',rescued,'damaged',damaged)
        mean = np.mean(metrics,0)
        print('macro',*[round(x,4) for x in mean],
              'deltas',*[round(x,4) for x in mean[2]-mean[:2]])


if __name__ == '__main__':
    main()
