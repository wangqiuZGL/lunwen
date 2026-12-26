"""Assemble the image registry and selected records from pinned local annotations."""
import gzip
import hashlib
import json
from pathlib import Path

import torch

D = Path(__file__).resolve().parent
R = D.parent
ROOT = R.parent
OUT = ROOT/'tmp/pilot106'


def read(path):
    return json.loads(path.read_bytes())


def main():
    schema = read(D/'pilot_splits.json')
    ann = ROOT/'tmp/instances_nogoogle.json'
    rgbfile = ROOT/'tmp/exp103/data/checks/rgb.json'
    for p in (ann,rgbfile):
        assert hashlib.sha256(p.read_bytes()).hexdigest()==schema['source_sha256'][p.name]
    data,rgb = read(ann),read(rgbfile)
    out, ids = {}, {}

    def rowpart(split, index, training):
        row = data[split][index]
        fields = ['image_id','width','height','bbox','expressions']+(['mask'] if training else [])
        rec = {f:row[f] for f in fields}
        rec['row'] = index
        if split=='train':
            token = hashlib.sha256(f'pilot106:95001:{index}'.encode()).hexdigest()
            rec['q'] = int(token[:8],16)%len(row['expressions'])
        else:
            assert len(row['expressions'])==1
            rec['q'] = 0
        ids[str(row['image_id'])] = [row['width'],row['height'],rgb[str(row['image_id'])]]
        return rec

    for name in ('train','calibration'):
        out[name] = [rowpart('train',j,name=='train') for j in schema[name]['rows']]
    for split,rows in schema['val'].items():
        pred = torch.load(R/'20261224-official-baselines/one_results'/f'{split}.pt',weights_only=True,map_location='cpu')
        assert pred['row'][rows].tolist()==rows
        out[split] = [dict(rowpart(split,j,False),reference=pred['pred'][j].tolist(),
                           reference_gt=pred['target'][j].tolist()) for j in rows]
    OUT.mkdir(exist_ok=True)
    (OUT/'records.json.gz').write_bytes(gzip.compress(json.dumps(out,separators=(',',':')).encode(),compresslevel=6,mtime=0))
    (OUT/'images.json').write_bytes(json.dumps(ids,separators=(',',':')).encode())
    print({k:len(v) for k,v in out.items()},len(ids),flush=True)


if __name__=='__main__':
    assert __debug__
    main()
