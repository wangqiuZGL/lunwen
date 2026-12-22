"""Independent verification of exported row indices. Pure CPU, no predictions."""
from pathlib import Path
import json,hashlib,sys
import torch
from data87 import read,VAL,TEST,SPLITS,require
from runtime_state78 import file_sha
from control87 import PLUS
def verify(data,folder,old):
    db=read(data)
    plan=json.loads((folder/'indices.json').read_text())
    stats=json.loads((folder/'audit.json').read_text())
    require(file_sha(folder/'indices.json')==stats['plan_sha'],'bad index bytes')
    def keys(rows):return {r['image_id'] for r in rows}
    held=set().union(*(keys(db[k]) for k in TEST))
    select=set().union(*(keys(db[k]) for k in VAL))
    for k in SPLITS:
        banned=held|select if k=='train' else held if k in VAL else set()
        require(plan[k]==[i for i,r in enumerate(db[k]) if r['image_id'] not in banned],'not maximal or leaked '+k)
    train=keys([db['train'][i] for i in plan['train']])
    report=dict(clean_train_images=len(train),train_eval_shared=len(train&(held|select)),
                test_images=len(held),raw_val_test_shared=len(held&select),
                clean_val_test_shared=len(held&{db[k][j]['image_id'] for k in VAL for j in plan[k]}),unchanged_test_queries=sum(len(db[k]) for k in TEST))
    if old:
        from collections import Counter
        report['legacy_plus']={}
        for s in ['train','val','testA','testB']:
            path=old/('unc+_'+s+'.pth')
            pins=json.loads((Path(__file__).parent/'pins.json').read_text())['files']
            require(file_sha(path)==(PLUS if s=='train' else pins[s+'_annotations']['sha256']),'legacy hash')
            rows=torch.load(path,weights_only=True,map_location='cpu')
            images={int(r[0].split('_')[-1].split('.')[0]) for r in rows}
            result=dict(images=len(images),phrases=len(rows),overlap_with_clean_train=len(train&images))
            if s!='train':
                require(not train&images,'legacy leakage')
                orig=Counter((int(f.split('_')[-1].split('.')[0]),tuple(b),q) for f,wh,b,q,m in rows)
                cur=Counter((r['image_id'],tuple(r['bbox']),q) for r in db[s+'_refcocoplus_unc'] for q in r['expressions'])
                result.update(exact_matches=sum((orig&cur).values()),legacy_only=sum((orig-cur).values()))
            report['legacy_plus'][s]=result
    print(json.dumps(report,indent=2))
if __name__=='__main__':verify(sys.argv[1],Path(sys.argv[2]),Path(sys.argv[3]) if len(sys.argv)>3 else None)

