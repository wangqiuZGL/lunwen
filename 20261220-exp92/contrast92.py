"""CPU diagnostic for experiment 91, using only its internal validation caches.

Run with python -B contrast92.py. All B descriptions and ground-truth boxes
are used for diagnosis only. They are unavailable to a single-query model.
"""
import sys
import json
from pathlib import Path
from collections import defaultdict

import torch

HERE = Path(__file__).resolve().parent
RUN = HERE.parent / '20261218-full91'
CACHE = RUN / 'completed'
ANNOTATIONS = HERE.parent / '20261218-full90/app/inputs/instances_nogoogle.json'
sys.dont_write_bytecode = True
sys.path.insert(0, str(RUN / 'app'))
from readout82 import iou, xy


def analyze(name, recorded, db):
    data = torch.load(CACHE / f'select_{name}.pt', map_location='cpu', weights_only=True)['cache']
    target, pred = data['target'], data['pred']
    correct = iou(pred, target) >= 0.5
    assert abs(100 * correct.sum().item() / len(correct) - recorded['coarse']['acc50']) < 1e-5
    rows = [db[name][j] for j in data['row'].tolist()]
    category = torch.tensor([r['category_id'] for r in rows])
    groups, references = defaultdict(list), defaultdict(list)
    keys = []
    for i, r in enumerate(rows):
        groups[r['image_id']].append(i)
        key = (r['image_id'], *target[i].tolist())
        keys.append(key)
        references[key].append(i)

    # All descriptions are in the same split. Ties use the first row in the cache.
    best = torch.full((len(rows),), -1.)
    rival = torch.full((len(rows),), -1, dtype=torch.long)
    for ids in groups.values():
        u = torch.tensor(ids)
        left, right = u.repeat_interleave(len(u)), u.repeat(len(u))
        allowed = (iou(target[left], target[right]) < 0.1) & (category[left] == category[right])
        match = iou(pred[left], target[right]).masked_fill(~allowed, -1)
        best[u], loc = match.reshape(len(u), -1).max(1)
        rival[u] = u[loc]

    grid = (torch.arange(24) + 0.5) / 24
    yy, xx = torch.meshgrid(grid, grid, indexing='ij')
    points = torch.stack((xx.flatten(), yy.flatten()), 1)
    low, high = xy(target).chunk(2, dim=1)
    inside = ((points >= low[:, None]) & (points < high[:, None])).all(-1)
    logits = data['scores'].float() * data['scale']
    assert logits.shape == inside.shape

    def evaluate(ids, opponents):
        a, b = inside[ids], inside[opponents]
        a, b = a & ~b, b & ~a
        valid = a.any(1) & b.any(1)
        a, b = a[valid], b[valid]
        left, right = ids[valid], opponents[valid]
        pairs = [(k, j) for k, row in enumerate(right.tolist()) for j in references[keys[row]]]
        if not pairs:
            raise ValueError('No eligible contrasts')
        k, j = torch.tensor(pairs).T

        def margin(z, l, r):
            return z.masked_fill(~l, -torch.inf).amax(1) - z.masked_fill(~r, -torch.inf).amax(1)

        def means(x):
            return torch.zeros(len(left)).index_add_(0, k, x.float()) / torch.bincount(k)

        own = margin(logits[left], a, b)
        other = means(margin(logits[j], a[k], b[k]))
        delta = own - other
        assert torch.isfinite(delta).all()
        return dict(eligible=len(ids), valid=len(left), own_positive=int((own > 0).sum()),
                    delta_positive=int((delta > 0).sum()), delta_zero=int((delta == 0).sum()),
                    delta_positive_pct=round(100 * int((delta > 0).sum()) / len(left), 4),
                    b_returns_b_pct=round(100 * means(correct[j]).double().mean().item(), 4),
                    b_returns_a_pct=round(100 * means(iou(pred[j], target[left[k]]) >= 0.5).double().mean().item(), 4),
                    median_own=float(own.median()), median_delta=float(delta.median()))

    wrong = torch.where(~correct & (best >= 0.5))[0]
    good = torch.where(correct & (best >= 0))[0]
    # An additional paired control keeps A and B fixed and requires another
    # expression for that very same target A to be localized correctly.
    matching = sorted({(j, int(rival[i])) for i in wrong.tolist()
                       for j in references[keys[i]] if correct[j]})
    m, n = torch.tensor(matching).T
    return dict(n=len(rows), wrong_to_b=evaluate(wrong, rival[wrong]),
                correct_with_rival=evaluate(good, rival[good]),
                correct_same_boxes=evaluate(m, n))


def main():
    torch.set_num_threads(2)
    db = json.loads(ANNOTATIONS.read_bytes())
    val = json.loads((CACHE / 'val.json').read_bytes())
    assert set(val) == {'val_refcoco_unc', 'val_refcocoplus_unc', 'val_refcocog_umd'}
    results = {name: analyze(name, recorded, db) for name, recorded in val.items()}
    totals = {}
    for group in ('wrong_to_b', 'correct_with_rival', 'correct_same_boxes'):
        total = {key: sum(row[group][key] for row in results.values())
                 for key in ('eligible', 'valid', 'own_positive', 'delta_positive', 'delta_zero')}
        total['delta_positive_pct'] = round(100 * total['delta_positive'] / total['valid'], 4)
        for field in ('b_returns_b_pct', 'b_returns_a_pct'):
            total[field] = round(sum(row[group][field] * row[group]['valid'] for row in results.values())
                                 / total['valid'], 3)
        totals[group] = total
    record = dict(
        scope='Experiment 91 coarse predictions on internal validation only. No test or training.',
        own='Peak logit inside A minus peak inside B using description a. Exclude shared cells and empty sides.',
        delta='Own minus mean of the same A-B margin over descriptions of B. Oracle diagnostic only.',
        rival='Same image, category and split, IoU(A,B)<0.1. Highest IoU(pred,B), first tie.',
        wrong_to_b='IoU(pred,A)<0.5 and IoU(pred,B)>=0.5.',
        correct_with_rival='IoU(pred,A)>=0.5. No minimum IoU(pred,B), so rivals may be easier.',
        correct_same_boxes='A correctly localized by another description in a wrong A-B pair. Unique (correct row,B) within split.',
        unit='One expression-rival pair. Repeated images and matched expressions are dependent. Totals pool pairs.',
        totals=totals, splits=results)
    (HERE / 'contrast.json').write_text(json.dumps(record, indent=2) + '\n', encoding='utf8')
    print(json.dumps(totals, indent=2))


if __name__ == '__main__':
    main()
