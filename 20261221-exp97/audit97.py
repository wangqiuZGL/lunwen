"""Re-run sampling and exclusion checks from original metadata, without model or images."""
from stage97 import P,D,mapping,load
from types import SimpleNamespace
import sys,os,json
os.environ['CUDA_VISIBLE_DEVICES']=''
sys.path.insert(0,str(D))
from run97 import Corpus,check_schedules
c=Corpus(SimpleNamespace(assets=mapping['assets/checks/rgb.json'].parents[1],indices=mapping['pilot.json'].parent))
plan=load(D/'protocol96.json')
check_schedules(c,plan)
train={c.train[i]['image_id'] for i in c.fit['pilot']}
val={r['image_id'] for v in c.val.values() for r in v}
hashes={str(i):c.rgb[i] for i in train|val}
assert len(train)==4880 and len(val)==2566 and len(hashes)==7446
assert hashes==load(D/'images96.json')
assert all([[r['width'],r['height']] for r in ds]==load(D/'valwh97.json')[k] for k,ds in c.val.items())
spec=c.schedule('pilot',epoch=0,seed=95001)
assert [(j,q,g) for j,q,g in spec[:4]]==[(r['row'],r['q'],True) for r in plan['first_group']]
assert sum(g for _,_,g in spec)==2838*4
report=dict(train_images=len(train),validation_images=len(val),checked_schedules=10,records=len(spec),
            validation_rows=sum(map(len,c.val.values())),metadata_partition_check=True,image_manifest_matches=True,
            image_files_checked_in_this_script=0)
(P/'audit.json').write_text(json.dumps(report,indent=2))
print(report)
