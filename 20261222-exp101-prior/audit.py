"""Independent point-estimate checks, separate from the bootstrap implementation."""
import json,math,hashlib
from pathlib import Path
from collections import Counter
from statistics import mean
D=Path(__file__).resolve().parent
C=D.parent.parent/'tmp/exp101'
read=lambda p:json.loads(p.read_bytes())
def main():
    m=read(D/'metrics.json');r=read(C/'plan.json')['rows']
    coverage=read(D/'coverage.json')
    locked=read(C/'plan.json')['sizes']
    def get(folder):
        vals=[a for f in (C/folder).glob('*.json') for a in read(f)]
        assert len(vals)==len(set(a['id'] for a in vals))
        return {a['id']:a for a in vals}
    p=get('probes');t=get('transfer')
    assert len(p)==360 and len(t)==132
    assert len(set(a['digest'] for a in r))==m['images']
    for i,a in enumerate(r):
        assert a['flag']==(p[i]['archive']>=.5)==(p[i]['base']>=.5)
        if i in t:
            assert not a['flag'] and abs(t[i]['base']-p[i]['archive'])<1e-3
    def recover(method):
        different=[]
        for name,(n,s) in locked.items():
            total=0.
            for b,size in [(False,n-s),(True,s)]:
                ix=[i for i,a in enumerate(r) if (a['split'],a['flag'])==(name,b)]
                assert len(ix)==(40 if b else 80)
                total+=size*mean(method(i) for i in ix)/n
            different.append(total)
        return mean(different)*100
    def check(a,b):assert abs(a-b)<.00001,(a,b)
    check(m['exact_baseline'],recover(lambda i:r[i]['flag']))
    for k in ['neutral','within','uniform']:
        check(m[k]['net'][0],recover(lambda i:(p[i][k]>=.5)-r[i]['flag']))
        check(m[k]['net75'][0],recover(lambda i:(p[i][k]>=.75)-(p[i]['base']>=.75)))
    check(m['target_assisted_union']['recovered'][0],recover(lambda i:not r[i]['flag'] and max(p[i]['within'],p[i]['uniform'])>=.5))
    for k in ['weight','feature','both','half','coordinate']:
        check(m['paired'][k]['net'][0],recover(lambda i:i in t and t[i][k]>=.5))
    check(m['paired']['exact_potential'],mean(100*coverage[k]['strong']/coverage[k]['n'] for k in locked))
    print('PASS: image count, eligibility, baseline, deltas, target union, 5 transfer estimates and coverage')
if __name__=='__main__':main()
