"""Post-hoc stress tests only. Original decision and single intervention remain unchanged."""
from intervention import *
from fit100 import sha
@torch.no_grad()
def main():
    torch.set_num_threads(1)
    c=Corpus(SimpleNamespace(assets=APP,indices=R/'20261220-exp92'))
    pairs=select(c)
    net=PooledGround(R.parent/'tmp/cpu97').eval()
    net.load_state_dict(load(R/'20261221-exp96/result/P/model10.pt'))
    src=read(D/'intervention.json')
    assert src['source']==sha(D/'intervention.py')
    all_data=defaultdict(list)
    for group,(t,changes) in enumerate(pairs):
        name=src['source'][:12]+'-'+str(t['id'])+'.pt'
        f=load(STORE/'intervention'/name)
        assert f['sha']==t['sha'] and f['pairs']==t['pairs']
        gt=torch.stack([box448(c.train[j]) for j,q in t['pairs']])
        for case in ('original_protocol','symmetric_cap','half_symmetric','quarter_symmetric'):
            hard=f['z'].clone()
            ctrl=f['z'].clone()
            for i,h,v in changes:
                cap=1 if case=='original_protocol' else min(1,2/float(v.abs().max()),2/float(h.abs().max()))
                scale=cap*dict(half_symmetric=.5,quarter_symmetric=.25).get(case,1)
                hard[i]+=scale*h
                ctrl[i]+=scale*v
            both=[overlap(score(z,t['wh'],f['x'],net,f['sc'])[1],gt) for z in (f['z'],hard,ctrl)]
            all_data[case].extend([[group]+[float(b[i]) for b in both] for i,h,v in changes])
    report={}
    for k,v in all_data.items():
        z=torch.tensor(v,dtype=torch.double)
        assert len(z)==18
        g,y=z[:,0],z[:,1:]
        count=(y>=.5).sum(0)
        gain=y[:,1]-y[:,2]
        per_image=torch.stack([gain[g==j].mean() for j in range(16)])
        report[k]=dict(hits=count.tolist(),mean_iou=y.mean(0).tolist(),
            hard_fixed=int(((y[:,0]<.5)&(y[:,1]>=.5)).sum()),hard_hurt=int(((y[:,0]>=.5)&(y[:,1]<.5)).sum()),
            hard_better_images=int((per_image>0).sum()),hard_worse_images=int((per_image<0).sum()),
            worst_leave_one_out=min(float(gain[g!=j].mean()) for j in range(16)))
        if k=='original_protocol':
            for j,n in enumerate(('original','hard','control')):
                assert abs(report[k]['mean_iou'][j]-src['summary'][n]['mean_iou'])<2.e-6
    print(report)
    (D/'sensitivity.json').write_text(json.dumps(dict(order=['unchanged','hard','control'],post_hoc=True,
          intervention_sha=sha(D/'intervention.json'),results=report),indent=2)+'\n')
if __name__=='__main__':main()
