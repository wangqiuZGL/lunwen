"""Benchmark accounting using only historical aggregate values."""
import csv,json
from pathlib import Path
from statistics import mean
D=Path(__file__).resolve().parent
rows=list(csv.DictReader((D.parent/'20261220-exp92/eight_splits.csv').read_text(encoding='utf-8-sig').splitlines()))
assert len(rows)==8 and len({x['split'] for x in rows})==8
deco=[float(t['DeCo-B']) for t in rows]
assert deco==[93.4,95.6,90.5,89.4,92.7,83.7,89.2,89.8]
baseline=[float(t['91 edge']) for t in rows]
gap=[x-y for x,y in zip(deco,baseline)]
res=dict(source='https://arxiv.org/html/2609.24409v1#S4',displayed=90.5,mean_of_rounded_columns=mean(deco),
         baseline91=mean(baseline),gap=mean(gap),target=mean(deco)-.5,required_gain=mean(gap)-.5,
         plus_and_g_share=sum(gap[3:])/sum(gap),refcoco_remaining_if_others_match=sum(gap[:3])/8,
         columns=[dict(split=t['split'],baseline=v,deco=d,gap=g) for t,v,d,g in zip(rows,baseline,deco,gap)])
print(res)
(D/'target.json').write_text(json.dumps(res,indent=2)+'\n')
