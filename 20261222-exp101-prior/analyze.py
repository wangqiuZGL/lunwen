"""No new model fitting: six-stratum estimates, RGB-cluster bootstrap."""
from prepare import *
import numpy as np
def merge(folder):
    ret={}
    for f in sorted((cache/folder).glob('*.json')):
        for item in json.loads(f.read_bytes()):
            assert item['id'] not in ret and item['err'] is not None
            ret[item['id']]=item
    return ret

def main():
    raw=(cache/'plan.json').read_bytes()
    assert sha(raw)=='58b8bcea6e4d131fe91417f2987d1c52411ce219442a54ba619006df07cdf416'
    locked=json.loads(raw)
    rows=locked['rows']
    sizes=locked['sizes']
    coverage=json.loads((D/'coverage.json').read_bytes())
    p=merge('probes');t=merge('transfer')
    pairs={(a['split'],a['position']):a for a in json.loads((cache/'pairs.json').read_bytes())}
    assert sorted(p)==list(range(360))
    assert set(t)=={i for i,a in enumerate(rows) if not a['flag'] and pairs[a['split'],a['position']]['peer']}
    arr=lambda entries,k:np.array([entries[i][k] if i in entries else 0. for i in range(len(rows))])
    hit=np.array([a['flag'] for a in rows])
    base=arr(p,'base');old=arr(p,'archive')
    assert np.array_equal(hit,base>=.5) and np.array_equal(hit,old>=.5)
    assert np.max(np.abs(old-base))<.001 and np.max(arr(p,'err'))<.001
    assert max(abs(t[i]['base']-old[i]) for i in t)<.001 and arr(t,'err').max()<.001
    groups,inv=np.unique([a['digest'] for a in rows],return_inverse=True)
    n=len(groups)
    rng=np.random.default_rng(101002)
    w=rng.multinomial(n,np.ones(n)/n,size=5000)[:,inv].astype(float)
    w=np.vstack([np.ones(len(rows)),w])
    masks=[np.array([a['split']==k for a in rows]) for k in splits]
    macro=np.zeros_like(w)
    for k,m in zip(splits,masks):
        N,S=sizes[k]
        assert N==coverage[k]['n'] and N-S==coverage[k]['miss']
        for flag,count in ((True,S),(False,N-S)):
            z=m&(hit==flag)
            assert z.sum()==(40 if flag else 80)
            block=w[:,z]
            macro[:,z]=block/block.sum(1,keepdims=True)*(count/N/3)
    assert np.allclose(macro.sum(1),1.)
    def est(v):
        a=100*(macro@np.asarray(v,dtype=float))
        return np.round([a[0],*np.quantile(a[1:],[.025,.975])],5).tolist()
    def cases(v):
        return [int(np.sum(v&m)) for m in masks]
    def comparison(values):
        ok=values>=.5
        gain=(~hit)&ok
        harm=hit&(~ok)
        return dict(gain=cases(gain),harm=cases(harm),recovered=est(gain),lost=est(harm),
            net=est(ok.astype(int)-hit),net75=est((values>=.75).astype(int)-(base>=.75)),
            mean_iou_delta=est(values-base))
    stats=dict(images=n,counts=sizes,exact_baseline=est(hit)[0],
               max_score_coarse_final_error=arr(p,'err').max(0).tolist(),
               max_iou_error=float(np.max(np.abs(base-old))),mismatches=int(np.sum((base>=.5)!=hit)),
               max_paired_error=float(arr(t,'err').max()))
    for k in ['neutral','within','uniform']:stats[k]=comparison(arr(p,k))
    union=(arr(p,'within')>=.5)|(arr(p,'uniform')>=.5)
    stats['target_assisted_union']=dict(recovered=est(union&~hit),counts=cases(union&~hit))
    eligible=np.array([i in t for i in range(360)])
    stats['paired']=dict(eligible=cases(eligible),sample_potential=est(eligible),
        exact_potential=100*sum(coverage[k]['strong']/coverage[k]['n'] for k in splits)/3)
    for prefix in ('','coarse_'):
        for k in ['weight','feature','both','half','coordinate']:
            v=arr(t,prefix+k)
            ref=arr(t,prefix+'base')
            right=(v>=.5)&eligible
            stats['paired'][prefix+k]=dict(hits=cases(right),threshold_pass_mass=est(right),
                net=est((v>=.5).astype(int)-(ref>=.5)),mean_iou_delta=est(v-ref))
    stats['paired']['feature_minus_weight']=est((arr(t,'feature')>=.5).astype(int)-(arr(t,'weight')>=.5))
    stats['paired']['half_minus_coordinate']=est((arr(t,'half')>=.5).astype(int)-(arr(t,'coordinate')>=.5))
    stats['paired']['additional_over_fg_union']=est((arr(t,'feature')>=.5)&~union)
    (D/'metrics.json').write_text(json.dumps(stats,indent=2,allow_nan=False)+'\n')
    for k in ['neutral','within','uniform','target_assisted_union']:print(k,stats[k])
    print('cover',stats['paired']['exact_potential'])
    for k in ['weight','feature','both','half','coordinate']:
        print(k,stats['paired'][k])
if __name__=='__main__':main()
