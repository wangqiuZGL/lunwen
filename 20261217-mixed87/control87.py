"""Build a matched single-domain control from experiment 85 source annotations."""
from collections import Counter
import argparse,random,torch,json
from pathlib import Path
from data87 import require,read,audit,subset,ids,rle,coco,SPLITS
from runtime_state78 import file_sha

PLUS='8d0bbb091cb587bc43e81d50f5b230804997de0726a9e1e1d73455e44cf484ac'
def grouped(path):
    require(file_sha(path)==PLUS,'wrong RefCOCO+ train artifact')
    raw=torch.load(path,map_location='cpu',weights_only=True)
    grouped={}
    for filename,wh,box,phrase,mask in raw:
        i=int(filename.split('_')[-1].split('.')[0])
        key=(i,tuple(box),json.dumps(mask,separators=(',',':')))
        if key not in grouped:
            grouped[key]=dict(image_id=i,width=wh['width'],height=wh['height'],bbox=box,
                              expressions=[],mask=mask)
        grouped[key]['expressions'].append(phrase)
    require(len(raw)==120191 and len({k[0] for k in grouped})==16992,'legacy lineage')
    return list(grouped.values())

def counter(rows):
    return Counter((r['image_id'],tuple(r['bbox']),' '.join(q.lower().split())) for r in rows for q in r['expressions'])

def matched(db,plan,path,seed,mode="plus"):
    count=len(subset(db['train'],plan['train'],20,seed))
    controls=grouped(path)
    usable=ids([db['train'][j] for j in plan['train']])
    eligible=[r for r in controls if r['image_id'] in usable]
    available=counter(db['train'])
    stats=dict(raw=len(controls),eligible=len(eligible),images=len(ids(eligible)),rows=count,
               phrases=sum(len(r['expressions']) for r in eligible),
               unmatched_phrases=sum((counter(eligible)-available).values()))
    require(len(eligible)>=count and not stats['unmatched_phrases'],'inconsistent control source '+str(stats))
    # Both controls have the same set and order of targets. Only the phrase pool differs.
    ids_sample=subset(eligible,list(range(len(eligible))),20,seed)
    chosen=[eligible[j] for j in ids_sample]
    pools={}
    for r in db['train']:
        key=(r['image_id'],tuple(r['bbox']),json.dumps(r['mask'],separators=(',',':')))
        pools.setdefault(key,[]).extend(r['expressions'])
    expanded=[]
    for r in chosen:
        key=(r['image_id'],tuple(r['bbox']),json.dumps(r['mask'],separators=(',',':')))
        pool=pools.get(key,[])
        require(set(r['expressions'])<=set(pool),'expression not matched to same mask')
        expanded.append(dict(r,expressions=pool))
    stats.update(rows=len(chosen),pooled_phrases=sum(len(r['expressions']) for r in expanded),
                 expanded_rows=sum(len(a['expressions'])>len(b['expressions']) for a,b in zip(expanded,chosen)))
    if mode=='pool':chosen=expanded
    require(not any(ids(chosen)&ids(db[k]) for k in SPLITS[1:]),'control leakage')
    dims={r['image_id']:(r['width'],r['height']) for r in db['train']}
    require(all((r['width'],r['height'])==dims[r['image_id']] and int(coco.area(rle(r)))>0 for r in chosen),'control mask/size')
    stats.update(selected_images=len(ids(chosen)),selected_phrases=sum(len(r['expressions']) for r in chosen))
    return chosen,stats
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('annotations')
    p.add_argument('plus')
    a=p.parse_args()
    db=read(a.annotations)
    plan,_=audit(db)
    print(json.dumps(matched(db,plan,a.plus,87001)[1],indent=2))

