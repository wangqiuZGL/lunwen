"""Preserve the original 25% subset while expanding to half of the clean image groups."""
import gzip
import hashlib
import json
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT/'tmp/exp107'
OUT = ROOT/'tmp/exp111_50'


def read(path):
    return json.loads(path.read_bytes())


def main():
    prior = read(BASE/'split_lock.json')
    paths = [ROOT/'tmp/instances_nogoogle.json',ROOT/'tmp/exp103/data/checks/indices.json',
             ROOT/'tmp/exp103/data/checks/rgb.json']
    for path in paths:
        assert hashlib.sha256(path.read_bytes()).hexdigest()==prior['source_sha256'][path.name]
    db,clean,rgb = (read(p) for p in paths)
    training = db['train']
    groups = defaultdict(list)
    for i in clean['train']:
        groups[rgb[str(training[i]['image_id'])]].append(i)
    assert len(groups)==24402
    sequence = sorted(groups,key=lambda g: hashlib.sha256(f'exp107:10701:{g}'.encode()).digest())
    assert sorted(i for g in sequence[:6101] for i in groups[g])==prior['rows_train']
    chosen = set(sequence[:12201])
    held = {rgb[str(row['image_id'])] for split in clean if split!='train' for row in db[split]}
    assert not chosen & held
    base_raw = (BASE/'records.json.gz').read_bytes()
    assert hashlib.sha256(base_raw).hexdigest()==prior['records_sha256']
    pack = json.loads(gzip.decompress(base_raw))
    old_rows = {r['row']:r for r in pack['train']}
    indices = sorted(i for g in chosen for i in groups[g])
    additional,category,rows = {},{},[]
    for i in indices:
        obj = training[i]
        category[str(i)] = obj['category_id']
        if i in old_rows:
            rows.append(old_rows[i])
            continue
        row = {k:obj[k] for k in ('image_id','width','height','bbox','mask','expressions')}
        row['q'] = int.from_bytes(hashlib.sha256(f'10701:{i}'.encode()).digest()[:4],'big')%len(row['expressions'])
        row['row'] = i
        rows.append(row)
        image = str(row['image_id'])
        additional[image] = [row['width'],row['height'],rgb[image]]
    pack['train'] = rows
    raw = gzip.compress(json.dumps(pack,separators=(',',':')).encode(),mtime=0)
    out_lock = dict(seed=prior['seed'],source_sha256=prior['source_sha256'],groups_train=len(chosen),
                    val=prior['val'],rows_train=indices,train_pool=prior['train_pool'],
                    parent_sha256=prior['records_sha256'],records_sha256=hashlib.sha256(raw).hexdigest())
    OUT.mkdir(exist_ok=True)
    (OUT/'records.json.gz').write_bytes(raw)
    for name,payload in [('split_lock.json',out_lock),('images.json',additional),('categories50.json',category)]:
        (OUT/name).write_text(json.dumps(payload,separators=(',',':')))
    print('EXPANDED',len(indices),len(chosen),'extra images',len(additional),flush=True)


if __name__=='__main__':
    main()
