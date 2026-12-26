"""Rebuild the frozen pilot indices against the pinned public data."""
import collections
import hashlib
import json
import sys
from pathlib import Path

import torch

D = Path(__file__).resolve().parent
R = D.parent
ROOT = R.parent
sys.path.insert(0,str(R/'20261218-full91/app'))
from readout82 import iou


def main():
    check = ROOT/'tmp/exp103/data/checks'
    ann = ROOT/'tmp/instances_nogoogle.json'
    overlap_filter = R/'20261222-exp102-oneref/validation_rgb_disjoint.json'
    files = (ann,check/'indices.json',check/'rgb.json',overlap_filter)
    sha = {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    assert tuple(sha.values())==(
        'b5760bc94c56840929129a3273f84638915c79f062ad242b47a64b87cc95f9a7',
        '6cd53ca3471033f7ebc0ba603674124217d621b35dd7e8878a9987ddff83ba19',
        '1ca0c792d50b8ef12c054de197f4c8a9c5eca7774370a33951849e55170266ab',
        'cbb1cd4161978d1363438a9aeaf06cca36ce876eaad936492c36b00e83d4f854',
    )
    db,index,rgb,allowed = (json.loads(p.read_bytes()) for p in files)
    assert len(index['train'])==113701
    groups = collections.defaultdict(list)
    for j in index['train']:
        groups[rgb[str(db['train'][j]['image_id'])]].append(j)
    seq = sorted(groups,key=lambda k:hashlib.sha256(('105-candidates-pilot-95001:'+k).encode()).hexdigest())
    out = dict(seed=95001,source_sha256=sha,val={},validation_baseline={})
    for name,selected in [('train',seq[:1024]),('calibration',seq[1024:1280])]:
        out[name] = dict(rgb_groups=len(selected),rows=sorted(j for g in selected for j in groups[g]))
    held_out = {rgb[str(row['image_id'])] for split in index if split!='train' for row in db[split]}
    assert not (set(seq[:1280])&held_out)
    torch.set_num_threads(2)
    for split in ('val_refcocoplus_unc','val_refcocog_umd'):
        rows = sorted(allowed[split])
        assert set(rows)<=set(index[split]) and len(rows)==len(set(rows))
        pred = torch.load(R/'20261224-official-baselines/one_results'/f'{split}.pt',weights_only=True,map_location='cpu')
        assert pred['row'][rows].tolist()==rows
        hits = int((iou(pred['pred'][rows],pred['target'][rows])>=.5).sum())
        out['val'][split] = rows
        out['validation_baseline'][split] = dict(hits=hits,n=len(rows),acc50=100*hits/len(rows))
    path = D/'pilot_splits.json'
    if path.exists():
        assert json.loads(path.read_bytes())==out
    else:
        path.write_text(json.dumps(out,indent=2)+'\n')
    print(out['validation_baseline'])


if __name__=='__main__':
    assert __debug__
    main()
