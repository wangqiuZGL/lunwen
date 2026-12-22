"""Paired validation only. Supports an offline regression check with archived 97-R."""
import argparse,json,sys
from collections import defaultdict
from pathlib import Path
import torch
D=Path(__file__).resolve().parent
ROOT=D.parent
sys.path.insert(0,str(ROOT/'20261221-exp96/app'))
from compare96 import scores,compare
from data95 import checked,VAL
from geometry95 import overlap

def wrong_count(pack,db):
    result={}
    for k in VAL:
        p=pack[k]
        byid=defaultdict(list)
        for j,(row,i) in enumerate(zip(p['row'].tolist(),p['id'].tolist())):
            t=db[k][row]
            assert i==t['image_id']
            byid[(i,t['category_id'])].append(j)
        left=[];right=[]
        for group in byid.values():
            for i in group:
                if not p['hit'][i]:
                    left.extend([i]*len(group));right.extend(group)
        a,b=torch.tensor(left,dtype=torch.long),torch.tensor(right,dtype=torch.long)
        valid=(overlap(p['gt'][a],p['gt'][b])<.1)&(overlap(p['box'][a],p['gt'][b])>=.5)
        result[k]=int(a[valid].unique().numel())
    return result

def analyze(ref,path,assets,e):
    plan=json.loads((D/'protocol99.json').read_bytes())
    rgb=checked(assets/'checks/rgb.json')
    db=checked(assets/'inputs/instances_nogoogle.json')
    indices=checked(assets/'checks/indices.json')
    left,meta=scores(ref,e)
    right,_=scores(path,e)
    for k in VAL:
        assert left[k]['row'].tolist()==indices[k]
    assert meta['macro']==plan['baseline'][str(e)]
    paired=compare(ref,path,e,rgb,plan)
    original=wrong_count(left,db)
    candidate=wrong_count(right,db)
    paired.update(wrong_before=original,wrong_after=candidate)
    if e==10:
        paired['pilot_criteria_met']=(paired['delta']['acc50']>=.5 and paired['ci95'][0]>0
                and paired['delta']['acc75']>=-.2 and sum(candidate.values())<sum(original.values()))
    return paired

if __name__=='__main__':
    if not __debug__:raise RuntimeError('Do not use python -O')
    p=argparse.ArgumentParser()
    p.add_argument('--reference',type=Path,default=ROOT/'20261221-exp96/result/P')
    p.add_argument('--assets',type=Path,default=ROOT/'20261218-full90/app')
    p.add_argument('--candidate',type=Path)
    p.add_argument('--epoch',type=int,choices=(2,6,10),default=10)
    p.add_argument('--self-test',action='store_true')
    a=p.parse_args()
    if a.self_test:
        ref=ROOT/'20261221-exp97/result/R'
        z=analyze(a.reference,ref,a.assets,10)
        assert round(z['delta']['acc50'],3)==-.254 and round(z['delta']['acc75'],3)==-.301
        assert [round(t,3) for t in z['ci95']]==[-.703,.193]
        assert not z['pilot_criteria_met']
        print('regression test passed',z['delta'],z['ci95'],z['wrong_before'],z['wrong_after'])
    else:
        if not a.candidate:p.error('--candidate must point to the new branch output directory P')
        print(json.dumps(analyze(a.reference,a.candidate,a.assets,a.epoch),indent=2))
