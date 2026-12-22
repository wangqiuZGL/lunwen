"""Diagnostic interventions at fixed encoder features, selected training rows only."""
from fit100 import D,R,STORE,sha,torch,read,load,box448,overlap,json,APP
from types import SimpleNamespace
from collections import defaultdict
import sys
sys.path.insert(0,str(R/'20261222-exp99-review'))
sys.path.append(str(R.parent/'tmp/syntax-audit-deps'))
from data95 import Corpus,mask56,key,load_image
from model96 import PooledGround
from torch.nn import functional as F

def select(c):
    info=read(R/'20261222-exp99-review/grad_scan.json')
    raw=R/'20261221-exp98/result/scan_rows.json'
    assert sha(raw)=='8e8c03d0e5fe2286f9371eb2d831ba86c3b288ca440c12ead4b67cd6a73a9d90'
    rows=read(raw)['rows']
    adj=defaultdict(list)
    for choices in c.links['pilot'].values():
        for a,b in choices:
            adj[a].append(b)
            adj[b].append(a)
    selected=[]
    for start in range(0,len(rows),4):
        frame=rows[start:start+4]
        image=frame[0][0]
        t=load(R.parent/'tmp'/info['cache']/f'{image}.pt')
        assert t['id']==image and t['sha']==info['sha'] and t['pairs']==[(v[1],v[2]) for v in frame]
        keys=[key(c.train[j]) for j,q in t['pairs']]
        masks={k:m for k,m in zip(keys,t['mask'])}
        if all(len(adj[k])==1 for k in keys):continue
        ds=[]
        for i,k in enumerate(keys):
            orig=keys[i^2]
            assert orig in adj[k] and k[0]==image
            others=[orig]+sorted(set(adj[k])-{orig})
            for v in others:
                if v not in masks:
                    masks[v]=F.avg_pool2d(mask56(c.train[c.alias[v][0][0]])[None,None],2).flatten()
            diff=masks[k]-torch.stack([masks[v] for v in others])
            a,b=diff.relu(),(-diff).relu()
            ok=(a.sum(1)>.05)&(b.sum(1)>.05)
            vect=a/a.sum(1,True).clamp_min(1e-6)-b/b.sum(1,True).clamp_min(1e-6)
            margin=(vect*t['z'][i]).sum(1).masked_fill(~ok,torch.inf)
            q=int(margin.argmin())
            if ok[0] and margin[0]>=1 and margin[q]<1:
                u=vect[q]
                step=u*min(float((1-margin[q])/u.square().sum()),float(2/u.abs().max()))
                ctrl=F.normalize(vect[0],dim=0)*step.norm()
                assert q!=0 and torch.isclose(step.norm(),ctrl.norm(),rtol=1.e-5) and step.abs().max()<=2.00001
                ds.append((i,step,ctrl))
        if ds:selected.append((t,ds))
    assert len(selected)==16 and sum(len(p) for t,p in selected)==18
    return selected

def score(z,wh,features,net,sc,use_new_map=True):
    whf=wh.float()
    span=(448*whf/whf.amax(1,keepdim=True)).round()
    start=((448-span)//2)/448
    keep=((net.grid>=start[:,None])&(net.grid<(start+span/448)[:,None])).all(-1)
    weight=z.masked_fill(~keep,-1.e4).softmax(-1)
    co=net.bbox_embed(net.visu_proj((weight[:,:,None]*features.float()).sum(1))).sigmoid()
    f=(z-net.bias)/net.log_scale.exp() if use_new_map else sc
    final=net.edge.refine(co,wh,f,net.log_scale.exp(),net.bias)
    return co,final

@torch.no_grad()
def main():
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    c=Corpus(SimpleNamespace(assets=APP,indices=R/'20261220-exp92'))
    items=select(c)
    assets=R.parent/'tmp/cpu97'
    weights=R/'20261221-exp96/result/P/model10.pt'
    assert sha(weights)=='df88f5b2d2624030a5d9715895045b18ea7f4bc158a135515a719c8902bab4b7'
    net=PooledGround(assets).eval()
    net.load_state_dict(load(weights))
    traces=[]
    err=0
    cache=STORE/'intervention'
    cache.mkdir(exist_ok=True,parents=True)
    fingerprint=sha(D/'intervention.py')
    for group,(t,changes) in enumerate(items):
        im=t['id']
        rec=[c.train[j] for j,q in t['pairs']]
        assert all(v['image_id']==im for v in rec)
        y=load_image(R.parent/'tmp/scan99-images'/f'COCO_train2014_{im:012d}.jpg',rec[0],c.rgb[im])
        wh=t['wh']
        text=[c.train[j]['expressions'][q].lower() for j,q in t['pairs']]
        gt=torch.stack([box448(q) for q in rec])
        file=cache/f'{fingerprint[:12]}-{im}.pt'
        if file.is_file():
            pack=load(file)
            assert pack['sha']==t['sha'] and pack['pairs']==t['pairs']
            x,sc,z=pack['x'],pack['sc'],pack['z']
        else:
            layers,words,pad=net.encoder(y.expand(4,-1,-1,-1),text,wh)
            _,sc,z=net.weights_and_logits(layers,words,pad,wh)
            x=layers[-1].clone()
            tmp=file.with_suffix('.part')
            torch.save(dict(x=x,sc=sc,z=z,pairs=t['pairs'],sha=t['sha']),tmp)
            tmp.replace(file)
        coarse,ref=score(z,wh,x,net,sc)
        delta=max(float((z-t['z']).abs().max()),float((ref-t['final']).abs().max()),
                  float((coarse-t['coarse']).abs().max()))
        err=max(err,delta)
        assert delta<2.e-5,delta
        assert torch.equal(overlap(ref,gt)>=.5,overlap(t['final'],gt)>=.5)
        base=overlap(ref,gt)
        data={'original':base}
        for index,tag in [(1,'hard'),(2,'control')]:
            updated=z.clone()
            for v in changes:updated[v[0]]+=v[index]
            for both in [True,False]:
                _,final=score(updated,wh,x,net,sc,both)
                data[tag if both else tag+'_pool_only']=overlap(final,gt)
        for i,step,ctrl in changes:
            entry=dict(group=group,max_step=float(step.abs().max()),max_ctrl=float(ctrl.abs().max()))
            entry.update({k:float(v[i]) for k,v in data.items()})
            traces.append(entry)
        print('verified',group+1,'of',len(items),flush=True)
    summary={}
    for tag in data:
        v=torch.tensor([q[tag] for q in traces],dtype=torch.float64)
        old=torch.tensor([q['original'] for q in traces],dtype=torch.float64)
        group=torch.tensor([q['group'] for q in traces])
        effects=torch.stack([(v-old)[group==j].mean() for j in range(len(items))])
        summary[tag]=dict(mean_iou=v.mean().item(),mean_change=(v-old).mean().item(),
            hits=int((v>=.5).sum()),fixed=int(((v>=.5)&(old<.5)).sum()),hurt=int(((v<.5)&(old>=.5)).sum()),
            images_improved=int((effects>0).sum()),images_worse=int((effects<0).sum()))
    assert summary['original']['hits']==2
    best=summary['hard']
    other=summary['control']
    advance=best['mean_iou']>other['mean_iou'] and best['hits']>max(2,other['hits'])
    report=dict(images=len(items),phrases_checked=64,cases=len(traces),max_replay_error=err,updates=0,
                source=fingerprint,plan=sha(D/'INTERVENTION_PLAN.md'),advance=advance,summary=summary,traces=traces)
    (D/'intervention.json').write_text(json.dumps(report,indent=2)+'\n')
    print(summary,advance)
if __name__=='__main__':main()
