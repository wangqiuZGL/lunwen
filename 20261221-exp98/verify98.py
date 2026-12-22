"""Check remote hashes and validate the local 8-way replay, sample IDs and scan counts."""
import sys,os,hashlib,json,itertools
from pathlib import Path
D=Path(__file__).resolve().parent
R=D/'result'
A=D.parent/'20261221-exp97'
sys.path.insert(0,str(A/'app'))
os.environ['CUDA_VISIBLE_DEVICES']=''
import torch
torch.set_num_threads(2)
from geometry95 import overlap
from data95 import VAL
import numpy as np
read=lambda f:json.loads(f.read_bytes())
def verify():
    for line in (R/'verification.sha256').read_text().splitlines():
        h,k=line.split()
        f=(D if k.endswith('.py') else R)/k
        assert hashlib.sha256(f.read_bytes()).hexdigest()==h,k
    for t in ['replay','scan','effects']:
        assert (R/(t+'.exit')).read_text().strip()=='0'
    data=read(R/'effects98.json')
    summary=read(R/'summary98.json')
    assert set(VAL)==set(summary)
    def load(f):return torch.load(f,map_location='cpu',weights_only=True)
    a,b=load(A/'app/reference/val10.pt'),load(A/'result/R/val10.pt')
    for k in VAL:
        d=load(R/(k+'.pt'))
        for tag,orig in [('P',a[k]),('R',b[k])]:
            for s in ['id','row','gt']:assert torch.equal(orig[s],d[s])
            torch.testing.assert_close(d['c'+tag],orig['coarse'],rtol=1e-4,atol=2e-5)
            torch.testing.assert_close(d[tag*3],orig['box'],rtol=1e-4,atol=2e-5)
            for th in [.5,.75]:
                assert torch.equal(overlap(d[tag*3],d['gt'])>=th,overlap(orig['box'],d['gt'])>=th)
            assert torch.isfinite(d['z'+tag]).all()
        for tags in itertools.product('PR',repeat=3):
            key=''.join(tags)
            val=overlap(d[key],d['gt'])
            obs=[float(t.double().mean())*100 for t in (val>=.5,val>=.75,val)]
            np.testing.assert_allclose(obs,summary[k][key],atol=1e-6)
            np.testing.assert_allclose(obs,[data['splits'][k][key][n] for n in ['acc50','acc75','miou']],atol=1e-6)
    z=read(R/'scan_rows.json')
    rows=[dict(zip(z['names'],v)) for v in z['rows']]
    m=read(R/'scan98.json')
    assert len({x['image'] for x in rows})==512 and len(rows)==2048
    assert not {x['image'] for x in rows}.intersection({i for obj in a.values() for i in obj['id'].tolist()})
    eligible=[x for x in rows if x['eligible']]
    matched=[x for x in rows if x['matched']]
    rescues=[x for x in eligible if x['alt']>=.5]
    assert len(eligible)==m['eligible'] and len(matched)==m['matched']
    assert sum(x['benefit']>1e-6 for x in matched)==m['active']
    assert m['passes']==(m['active_fraction']>=.05 and m['active_images']>=50)
    assert not m['passes']
    extra={'raw_q_rescue':len(rescues),'raw_q_rescue_matched':sum(x['matched'] for x in rescues),
           'positive_q_ge_01':sum(x['q']>=.01 for x in eligible),'positive_q_ge_01_matched':sum(x['q']>=.01 for x in matched),
           'median_rival_mass':{k:float(np.median([x['mass'] for x in group])) for k,group in [('eligible',eligible),('matched',matched),('rescues',rescues)]}}
    print(extra)
    (R/'local_check.json').write_text(json.dumps(dict(verified=True,scan=extra,validation_rows=sum(len(x['gt']) for x in a.values()),training_steps=0),indent=2))
if __name__=='__main__':verify()
