"""Pair descriptions only within an identical annotated instance."""
from prepare import *
from collections import defaultdict
def match():
    assets=root/'20261218-full90/app'
    data=(assets/'inputs/instances_nogoogle.json').read_bytes()
    assert sha(data)=='b5760bc94c56840929129a3273f84638915c79f062ad242b47a64b87cc95f9a7'
    db=json.loads(data);del data
    idx=json.loads((assets/'checks/indices.json').read_bytes())
    hashes=json.loads((assets/'checks/rgb.json').read_bytes())
    def key(r):
        return (r['image_id'],r['category_id'],tuple(r['bbox']),sha(json.dumps(r['mask'],sort_keys=True).encode()))
    def clean(s):return ' '.join(s.lower().split())
    train=defaultdict(set)
    excluded={hashes[str(db[s][i]['image_id'])] for s in idx if s.startswith('test') for i in idx[s]}
    for i in idx['train']:
        r=db['train'][i]
        train[key(r)].update(map(clean,r['expressions']))
        excluded.add(hashes[str(r['image_id'])])
    count=[len(v) for v in train.values()]
    info=dict(train_instances=len(count),train_phrases=sum(count),at_least_two=sum(n>=2 for n in count),
              phrases_with_peer=sum(n for n in count if n>=2))
    del train
    pool=defaultdict(list)
    for k in splits:
        h=load(source/('select_'+k+'.pt'))
        x=h['cache']
        assert x['row'].tolist()==idx[k]
        ious=overlap(h['predictions']['edge84001'],x['target']).tolist()
        for j,row in enumerate(idx[k]):
            r=db[k][row];digest=hashes[str(r['image_id'])]
            assert digest not in excluded
            s=r['expressions'][int(x['query'][j])].lower()
            pool[key(r)].append(dict(split=k,position=j,digest=digest,text=s,iou=ious[j]))
    del db
    pairs=[]
    for group in pool.values():
        for a in group:
            others=[b for b in group if clean(a['text'])!=clean(b['text'])]
            good=[b for b in others if b['iou']>=.75]
            pairs.append(dict(**a,other=bool(others),other_hit=any(b['iou']>=.5 for b in others),
                              same=any(b['split']==a['split'] for b in good),
                              cross=any(b['split']!=a['split'] for b in good),
                              peer=max(good,key=lambda v:v['iou']) if good else None))
    info.update(val_images=len({a['digest'] for a in pairs}),val_instances=len(pool))
    for k in splits:
        rows=[a for a in pairs if a['split']==k]
        fail=[a for a in rows if a['iou']<.5]
        info[k]=dict(n=len(rows),miss=len(fail),strong=sum(a['peer'] is not None for a in fail),
                     **{u:sum(a[u] for a in fail) for u in ('other','other_hit','same','cross')})
    (cache/'pairs.json').write_text(json.dumps(pairs),encoding='utf8')
    (D/'coverage.json').write_text(json.dumps(info,indent=2)+'\n')
    print(info)
if __name__=='__main__':
    torch.set_num_threads(1)
    match()
