"""Score the locked joint checkpoint across the eight official REC splits."""
import gzip
import hashlib
import json
from pathlib import Path

import torch

from train107 import Full107, MixedSamples, pixel_iou
from tune107 import TunableOneRef

ROOT = Path(__file__).resolve().parent


class OfficialSamples(MixedSamples):
    def __getitem__(self,index):
        values = super().__getitem__(index)
        values['instancevg'] = torch.tensor(self.rows[index]['instancevg'],dtype=torch.float64)
        return values


def instance_iou(box,wh,bbox):
    cap = (wh.double()-1).repeat(1,2)
    a = torch.minimum(box.clamp_min(0),cap)
    b = torch.minimum(torch.cat((bbox[:,:2],bbox[:,:2]+bbox[:,2:]),1).clamp_min(0),cap)
    inter = (torch.minimum(a[:,2:],b[:,2:])-torch.maximum(a[:,:2],b[:,:2])).clamp_min(0).prod(1)
    return inter/((a[:,2:]-a[:,:2]).prod(1)+(b[:,2:]-b[:,:2]).prod(1)-inter).clamp_min(1e-8)


@torch.no_grad()
def main():
    torch.set_num_threads(2)
    torch.cuda.set_device(0)
    chosen = json.loads((ROOT/'tune107/selected.json').read_bytes())
    p = Path(chosen['weights'])
    assert hashlib.sha256(p.read_bytes()).hexdigest()==chosen['sha256']
    cp = torch.load(p,weights_only=True,map_location='cpu')
    encoder = TunableOneRef()
    if 'tail' in cp:
        encoder.tail.load_state_dict(cp['tail'],strict=True)
    head = Full107(encoder.net.bbox_embed).cuda().eval()
    head.load_state_dict(cp['weights'],strict=True)
    pack = json.loads(gzip.decompress((ROOT/'official_assets/records.json.gz').read_bytes()))
    out = ROOT/'official107'
    out.mkdir(exist_ok=True)
    report = {}
    for split, rows in pack.items():
        loader = torch.utils.data.DataLoader(OfficialSamples(rows,encoder.transforms),
                                             batch_size=48,num_workers=8,pin_memory=True)
        metrics,ids,images,prediction = [],[],[],[]
        for b in loader:
            features = encoder(b)
            box = head(features,b['wh'].cuda(),b['valid'].cuda())[1].cpu()
            scores = [pixel_iou(v,b['wh'],b['pixel_gt']) for v in (b['reference'],b['old105'],box)]
            scores.append(instance_iou(b['instancevg'],b['wh'],b['pixel_gt']))
            metrics.append(torch.stack(scores,1))
            ids.append(b['row'])
            images.append(b['image_id'])
            prediction.append(box)
        iou = torch.cat(metrics)
        row = torch.cat(ids)
        assert row.tolist()==[r['row'] for r in rows]
        labels = ('OneRef-B','105','107','InstanceVG-B')
        hits = (iou>=.5).sum(0)
        report[split] = dict(n=len(row), acc50={k:100*int(v)/len(row) for k,v in zip(labels,hits)})
        torch.save(dict(row=row,image=torch.cat(images),iou=iou,pred=torch.cat(prediction)),out/f'{split}.pt')
        print('OFFICIAL',split,json.dumps(report[split]),flush=True)
    summary = dict(selected=chosen,splits=report,macro={
        k:sum(v['acc50'][k] for v in report.values())/len(report) for k in labels})
    (out/'summary.json').write_text(json.dumps(summary,indent=2))
    print('OFFICIAL_DONE',json.dumps(summary['macro']),flush=True)


if __name__ == '__main__':
    main()
