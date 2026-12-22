"""Aggregate local validation diagnostics, no model loading, no GPU."""
from pathlib import Path
from statistics import mean,median
import json, csv, hashlib
p=Path(__file__).resolve().parent
def read(f):
    return json.loads((p/f).read_bytes())
m=read("paired_mass.json")
v=sum(m.values(),[])
a=[x for x in v if x["alt_count"]]
u=[x for x in v if x["alternatives"]]
out={"coarse":{"total":len(v),"median_share":median(x["share"] for x in v),
   "majority":sum(x["share"]>.5 for x in v),"has_other":len(u),
   "avg_random_other_hit":mean(mean(y[1] for y in x["alternatives"]) for x in u),
   "any_success":len(a),"hard_median":median(x["share"] for x in a),
   "other_median":median(x["alt_median"] for x in a),
   "other_over_95":sum(x["alt_median"]>.95 for x in a),
   "cross":sum(x["share"]<.5<x["alt_median"] for x in a),
   "per_split":{k:[len(vv),sum(x["alt_count"]>0 for x in vv)] for k,vv in m.items()}}}
q=read("subset.json")
r=read("intervention.json")
assert len(q)==3*len(r)
assert all((x["split"],x["row"],x["image"])==(y["split"],y["row"],y["image"]) for x,y in zip(q[::3],r))
def best(z,skip=0):
    return max(range(skip,len(z)),key=z.__getitem__)
out["replay"]={"images":len(set(x["image"] for x in q)),"max_diff":max(x["error"] for x in q)}
for j,kind in enumerate(["failed","same_target","other_target"]):
    group=q[j::3]
    def hits(key):
        return sum(x["iou"][key(x)]>=.5 for x in group)
    out["replay"][kind]=dict(n=len(group),old=hits(lambda x:0),any_new=sum(max(x["iou"][1:])>=.5 for x in group),
       direct=hits(lambda x:best(x["ranks"])),without_old=hits(lambda x:best(x["ranks"],1)),
       readout=hits(lambda x:best(x["same_readout"])),positive_gain=sum(max(x["gain"])>0 for x in group),
       gain0=hits(lambda x:1+best(x["gain"]) if max(x["gain"])>0 else 0))
out["intervention"]={k:dict(hit=sum(x["scores"][k]>=.5 for x in r),mean_iou=mean(x["scores"][k] for x in r)) for k in r[0]["scores"]}
out["delta_identity"]=max(abs(x["scores"]["unchanged"]-x["scores"]["identity"]) for x in r)
out["overlap_hits"]=sum(x["scores"]["full_map"]>=.5 and x["scores"]["values_only"]>=.5 for x in r)
out["mask_teacher_overlap"]=sum(x["scores"]["full_map"]>=.5 and x["scores"]["uniform_target"]>=.5 for x in r)
d=[s["both"]-s["values_only"]-s["full_map"]+s["unchanged"] for s in (x["scores"] for x in r)]
out["interaction_iou"]=dict(avg=mean(d),med=median(d),positive=sum(v>0 for v in d))
def assign(j00,j10,j01,j11):
    gp=(j10-j00+j11-j01)/2
    gv=(j01-j00+j11-j10)/2
    assert abs(gp+gv-(j11-j00))<1e-9
    if j11<.6 or j11-j00<.1:
        return None
    return max(0,gp)/(max(0,gp)+max(0,gv))
assert assign(0,1,0,1)==1 and assign(0,0,1,1)==0
assert assign(0,0,0,1)==.5 and assign(.9,.9,.9,.9) is None
wp=[assign(s["unchanged"],s["full_map"],s["values_only"],s["both"]) for s in (x["scores"] for x in r)]
wp=[v for v in wp if v is not None]
out["diagnostic_weights_only"]={"eligible":len(wp),"P_ge_60":sum(v>=.6 for v in wp),"V_ge_60":sum(1-v>=.6 for v in wp),"median_P":median(wp) if wp else None}
e=p.parent/"20261220-exp92"
with (e/"eight_splits.csv").open(encoding="utf-8-sig") as f:
    rows=list(csv.DictReader(f))
out["public"]={k:mean(float(x[k]) for x in rows) for k in ("91 edge","OneRef-B","DeCo-B")}
out["sha256"]={x.name:hashlib.sha256(x.read_bytes()).hexdigest() for x in [p/"paired_mass.json",p/"subset.json",p/"intervention.json",e/"pilot_results/result2.json",e/"eight_splits.csv"]}
(p/"summary.json").write_text(json.dumps(out,indent=2),encoding="utf-8")
print(json.dumps(out,ensure_ascii=False,indent=2))
