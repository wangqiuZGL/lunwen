"""Run inside a clean /root/exp89 after restoring source89.tar and original data.
Pass the extracted snapshot folder (containing replay/) as argv[1].
If a prior best is required pass that extracted snapshot folder as well."""
from pathlib import Path
import sys,json,shutil
base=Path(__file__).resolve().parent
sys.path.insert(0,str(base/'pilot'))
import pilot89 as v
r=v.r
snap=Path(sys.argv[1])/'replay'
out=base/'replay'
assert not out.exists() or not any(out.iterdir())
protocol=v.read(snap/'protocol89.json')
assert protocol['runner']==v.file_sha(base/'replay89.py')
identity=v.json_sha(protocol)
hist=v.read(snap/'history.json')
def check(p,h):
    s=r.load(p/'latest.pt')
    assert s['id']==identity and s['history']==h and s['stage']==h[-1]['stage']
    assert s['optimizer']['state'] and s['model']
    if s['stage']=='full':
        assert max(int(x['step']) for x in s['optimizer']['state'].values())==717*h[-1]['epoch']
    return s
check(snap,hist)
stage=hist[-1]['stage']
best=r.select(hist,stage)
label=stage+str(best['epoch'])
dest=base/'restoring89'
dest.mkdir()
for f in snap.iterdir():
    if f.is_file():shutil.copyfile(f,dest/f.name)
p=dest/(stage+'_'+str(best['epoch'])+'.pt')
if not p.exists():
    source=snap if best==hist[-1] else Path(sys.argv[2])/'replay'
    s=check(source,hist[:hist.index(best)+1])
    v.atomic_checkpoint(p,dict(id=identity,model=s['model'],stage=stage,epoch=best['epoch']))
assert v.file_sha(p)==best['sha256'], 'best checkpoint hash mismatch'
if stage=='full' and hist[-1]['epoch']==8:
    v.atomic_json(dest/'lock.json',dict(id=identity,best=best))
dest.rename(out)
print('Validated',stage,hist[-1]['epoch'],'best',label)
