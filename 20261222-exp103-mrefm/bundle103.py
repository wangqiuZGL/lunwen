"""Stage locally under tmp/exp103. No transfers, training or activation of a GPU."""
from pathlib import Path
import json,hashlib,shutil,zipfile
D=Path(__file__).resolve().parent
R=D.parent
T=R.parent/'tmp/exp103'
A=R/'20261221-exp96/app'
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
assert not (T/'M103').exists()
pins={'init448.pt':sha(T/'init448.pt')}
assert pins['init448.pt']==json.loads((D/'cpu.json').read_bytes())['file_sha256']
def add(path,name):
    q=T/name
    q.parent.mkdir(parents=True,exist_ok=True)
    shutil.copyfile(path,q)
    pins[name]=sha(q)
codes=json.loads((A/'code96.json').read_bytes())
for f in ['run96.py','data95.py','edge95.py','geometry95.py','backbone95.py','model95.py','model96.py','train.py','scan.py','smoke.py','helpers.py','images96.json','protocol96.json']:
    assert sha(A/f)==codes[f]
    add(A/f,'app/'+f)
for f in ['inputs/instances_nogoogle.json','checks/indices.json','checks/rgb.json']:
    add(R/'20261218-full90/app'/f,'data/'+f)
for f in ['pilot.json','train_pairs.json']:add(R/'20261220-exp92'/f,'data/'+f)
for f in ['beit3.spm','beit3_base_indomain_patch16_224.pth']:add(R.parent/'tmp/cpu97'/f,'base/'+f)
for f in ['cpu.json','run103.py']:add(D/f,f)
(T/'pins.json').write_text(json.dumps(pins,indent=2)+'\n')
z=T.parent/'exp103-local.zip'
with zipfile.ZipFile(z,'w',compression=zipfile.ZIP_STORED) as archive:
    for name in [*pins,'pins.json']:archive.write(T/name,name)
with zipfile.ZipFile(z) as archive:
    assert archive.testzip() is None
print(z.name,z.stat().st_size,sha(z))
