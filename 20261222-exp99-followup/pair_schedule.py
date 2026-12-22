"""Train-only replay of the 96-P schedule. Change only repeated pair choices.
Same number of images, batches and steps, no updates or model access.
"""
import hashlib, json, sys, random
from collections import Counter, defaultdict
from types import SimpleNamespace
from pathlib import Path
D=Path(__file__).resolve().parent
R=D.parent
sys.path.insert(0,str(R/'20261221-exp96/app'))
from data95 import Corpus, key

def digest(x):
    return hashlib.sha256(json.dumps(x).encode()).hexdigest()

def canonical(a,b):
    return tuple(sorted((a,b)))

class PairCycle:
    """Keep a historical choice whenever possible. Fill unseen pairs before repeats."""
    def __init__(self,c,stage,seed):
        self.c=c
        self.links=c.links[stage]
        self.seen=Counter()
        self.rng=random.Random(seed)
        self.last=-1
        self.eligible={canonical(a,b) for pairs in self.links.values() for a,b in pairs}
        assert len(self.eligible)==sum(map(len,self.links.values()))
    def step(self,spec,epoch):
        assert epoch==self.last+1
        self.last=epoch
        out=list(spec)
        for i,part in enumerate(spec):
            if not part[2] or i%4:continue
            before=spec[i:i+4]
            a,x,b,y=[key(self.c.train[j]) for j,_,paired in before if paired]
            assert a==x and b==y and a!=b and a[0]==b[0]
            choice=canonical(a,b)
            assert choice in self.eligible
            edges=self.links[a[0]]
            if self.seen[choice] and len(edges)>1:
                options=[edge for edge in edges if self.seen[canonical(*edge)]==0]
                if options:
                    u,v=self.rng.choice(options)
                    choice=canonical(u,v)
                    # Retain both identical phrases whenever an object is unchanged.
                    orig={a:before[:2],b:before[2:]}
                    rows=[]
                    for k in (u,v):
                        if k in orig:
                            rows.extend(orig[k])
                        else:
                            rows.extend((j,q,True) for j,q in self.rng.sample(self.c.alias[k],2))
                    out[i:i+4]=rows
            self.seen[choice]+=1
        return out

def replay():
    c=Corpus(SimpleNamespace(assets=R/'20261218-full90/app',indices=R/'20261220-exp92'))
    def image(row):return c.train[row[0]]['image_id']
    def obj(row):return key(c.train[row[0]])
    def phrase(row):
        j,q,_=row
        return obj(row),' '.join(c.train[j]['expressions'][q].lower().split())
    def groups(seq):
        for i in range(0,len(seq),32):
            batch=seq[i:i+32]
            n=sum(paired for _,_,paired in batch)
            assert n%4==0 and all(p for _,_,p in batch[:n])
            for j in range(0,n,4):
                a,x,b,y=batch[j:j+4]
                assert obj(a)==obj(x) and obj(b)==obj(y) and obj(a)!=obj(b)
                assert phrase(a)!=phrase(x) and phrase(b)!=phrase(y)
                edge=canonical(obj(a),obj(b))
                assert edge in cycle.eligible
                yield edge
    cycle=PairCycle(c,'pilot',99003)
    allowed=set(c.fit['pilot'])
    stats={k:Counter() for k in ('historical','cycle')}
    texts={k:set() for k in stats}
    phrases={k:set() for k in stats}
    relation={k:set() for k in stats}
    trace=[]
    times=Counter()
    first=[]
    for e in range(10):
        spec=c.schedule('pilot',epoch=e,seed=95001)
        record=json.loads((R/'20261221-exp96/result/P'/f'train{e+1}.json').read_bytes())
        assert digest(spec)==record['schedule']
        alt=cycle.step(spec,e)
        assert len(spec)==len(alt)==22710
        assert all(u[2]==v[2] and image(u)==image(v) and (u==v or u[2]) and v[0] in allowed for u,v in zip(spec,alt))
        entries=[list(groups(s)) for s in [spec,alt]]
        assert len(entries[0])==len(entries[1])==2838
        times.update(a[0] for a,b in entries[0])
        limit=sum(min(t,len(cycle.links[i])) for i,t in times.items())
        if e==0:
            seen=set()
            for i in range(0,len(spec),4):
                if spec[i][2] and image(spec[i]) not in seen:
                    seen.add(image(spec[i]))
                    first.extend([image(row),row[0],row[1]] for row in spec[i:i+4])
                    if len(seen)==512:break
            check=json.loads((R/'20261221-exp98/result/scan_rows.json').read_bytes())['rows']
            assert first==[x[:3] for x in check]
        report=dict(epoch=e+1,maximum_distinct=limit,replaced=sum(u!=v for u,v in zip(*entries)))
        for label,seq,edges in zip(stats,[spec,alt],entries):
            hist=stats[label]
            hist.update(edges)
            texts[label].update(map(phrase,seq))
            paired=[v for v in seq if v[2]]
            phrases[label].update(map(phrase,paired))
            for i in range(0,len(paired),4):
                for j in range(4):
                    relation[label].add((phrase(paired[i+j]),obj(paired[i+(j^2)])))
            missing=cycle.eligible-hist.keys()
            report[label]=dict(distinct_pairs=len(hist),unseen_pairs=len(missing),
                images_with_gaps=len({p[0][0] for p in missing}),pairs_seen_once=sum(v==1 for v in hist.values()),
                unique_paired_phrases=len(phrases[label]),unique_all_phrases=len(texts[label]),
                unique_phrase_rival=len(relation[label]),schedule=digest(seq))
        assert len(cycle.seen)==len(stats['cycle'])==limit
        trace.append(report)
    assert len(texts['historical'])==51892
    return dict(paired_images=len(cycle.links),eligible_pairs=len(cycle.eligible),training_rows=22710,
                groups_per_epoch=2838,updates=0,scan_schedule_match=len(first),trace=trace)

if __name__=='__main__':
    result=replay()
    print(result['eligible_pairs'],result['trace'][-1])
    (D/'pair_schedule.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
