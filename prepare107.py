"""Freeze a quarter of the clean mixed train set and fixed validation comparisons."""
import gzip
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
LOGS = HERE.parent
OUT = ROOT / 'tmp/exp107'
SEED = 10701
VAL = ('val_refcoco_unc', 'val_refcocoplus_unc', 'val_refcocog_umd')


def load_json(path):
    return json.loads(path.read_bytes())


def intersection_over_union(a, b):
    iw = max(0, min(a[0]+a[2], b[0]+b[2])-max(a[0], b[0]))
    ih = max(0, min(a[1]+a[3], b[1]+b[3])-max(a[1], b[1]))
    cross = iw*ih
    return cross / max(a[2]*a[3]+b[2]*b[3]-cross, 1e-8)


def center_distance(a, b):
    return sum((a[i]+a[i+2]/2-b[i]-b[i+2]/2)**2 for i in (0,1))


def main():
    torch.set_num_threads(2)
    paths = (
        ROOT/'tmp/instances_nogoogle.json',
        ROOT/'tmp/exp103/data/checks/indices.json',
        ROOT/'tmp/exp103/data/checks/rgb.json',
        LOGS/'20261222-exp102-oneref/validation_rgb_disjoint.json',
    )
    prior = load_json(LOGS/'20261226-oneref-instance-readout/pilot_splits.json')
    digests = {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    assert digests == prior['source_sha256']
    annotations, indices, rgb, validation = map(load_json, paths)
    train = annotations['train']
    groups = defaultdict(list)
    for j in indices['train']:
        groups[rgb[str(train[j]['image_id'])]].append(j)
    assert len(indices['train']) == 113701 and len(groups) == 24402
    order = sorted(groups, key=lambda g: hashlib.sha256(f'exp107:{SEED}:{g}'.encode()).digest())
    group_keys = set(order[:6101])
    evaluation_groups = {rgb[str(rec['image_id'])] for key in indices if key != 'train'
                         for rec in annotations[key]}
    assert not (group_keys & evaluation_groups)
    rows = sorted(j for group in group_keys for j in groups[group])
    peers = defaultdict(dict)
    for j in rows:
        rec = train[j]
        peers[rec['image_id'], rec['category_id']].setdefault(tuple(rec['bbox']), j)
    images = {}

    def record(split, j):
        rec = annotations[split][j]
        out = {k:rec[k] for k in ('image_id','width','height','bbox','expressions')}
        out['q'],out['row'] = 0,j
        image = str(rec['image_id'])
        images[image] = [rec['width'],rec['height'],rgb[image]]
        return out

    training = []
    for j in rows:
        row = record('train',j)
        rec = train[j]
        alternatives = peers[rec['image_id'],rec['category_id']]
        box = rec['bbox']
        negatives = [(center_distance(box,b),k) for b,k in alternatives.items()
                     if tuple(box) != b and intersection_over_union(box,b) <= .10]
        row['mask'] = rec['mask']
        row['negative'] = min(negatives)[1] if negatives else None
        row['q'] = int.from_bytes(hashlib.sha256(f'{SEED}:{j}'.encode()).digest()[:4],'big') % len(row['expressions'])
        training.append(row)
    pack = {'train':training}
    expected = {}
    for split in VAL:
        selected = sorted(validation[split])
        assert len(set(selected))==len(selected) and set(selected)<=set(indices[split])
        saved = LOGS/'20261224-official-baselines/one_results'/f'{split}.pt'
        a = torch.load(saved,weights_only=True,map_location='cpu')
        saved105 = LOGS/'20261223-exp105-91-oneref/full105_S'/f'official_{split}.pt'
        b = torch.load(saved105,weights_only=True,map_location='cpu')
        assert a['row'][selected].tolist() == selected == b['cache']['row'][selected].tolist()
        torch.testing.assert_close(a['target'][selected], b['cache']['target'][selected], atol=1e-6, rtol=0)
        pack[split] = [
            dict(record(split,j), reference=a['pred'][j].tolist(),
                 reference_gt=a['target'][j].tolist(), old105=b['predictions']['edge84001'][j].tolist())
            for j in selected
        ]
        assert all(len(r['expressions']) == 1 for r in pack[split]) and not a['query'][selected].any()
        expected[split] = selected

    OUT.mkdir(exist_ok=True)
    encoded = gzip.compress(json.dumps(pack,separators=(',',':')).encode(),compresslevel=5,mtime=0)
    (OUT/'records.json.gz').write_bytes(encoded)
    (OUT/'images.json').write_text(json.dumps(images,separators=(',',':')),encoding='utf-8')
    (OUT/'split_lock.json').write_text(json.dumps(dict(
        seed=SEED, source_sha256=digests, groups_train=len(group_keys),
        rows_train=rows, val=expected, train_pool=len(indices['train']),
        same_category_negative_rows=sum(r['negative'] is not None for r in training),
        records_sha256=hashlib.sha256(encoded).hexdigest()),indent=2),encoding='utf-8')
    print({k:len(v) for k,v in pack.items()},'images',len(images),
          'negative rows',sum(r['negative'] is not None for r in training),flush=True)


if __name__ == '__main__':
    main()
