from pathlib import Path
"""Verify and package locally, no cloud, credentials or images."""
from stage97 import P,D,mapping,sha,load
import json,zipfile,tempfile,os,sys,subprocess,hashlib,shutil
assert load(P/'audit.json')['checked_schedules']==10
assert load(P/'tests.json')['passed'] and load(P/'tests.json')['no_gain_rejected']
assert all(load(P/f'real_{k}.json')['cpu']=='pass' for k in ['init','archived'])
assert all(sha(D/k)==v for k,v in load(D/'protocol96.json')['sources'].items())
core=[f for f in D.glob('*.py') if f.name not in ('real97.py','example97.py')]
core+=list((D/'reference').glob('*'))
core+=[D/s for s in ('protocol96.json','images96.json','valcat97.json','valwh97.json')]
for f in core:
    if f.suffix=='.py':compile(f.read_bytes(),str(f),'exec')
lock={f.relative_to(D).as_posix():sha(f) for f in sorted(core)}
code=D/'code97.json'
code.write_text(json.dumps(lock,indent=2))
def pack(name,entries):
    out=P/name
    with zipfile.ZipFile(out,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=2) as z:
        for k,v in entries.items():z.write(v,k)
    with zipfile.ZipFile(out) as z:
        assert set(z.namelist())==set(entries)
        for k,v in entries.items():
            h=hashlib.sha256()
            with z.open(k) as r:
                for block in iter(lambda:r.read(1<<20),b''):h.update(block)
            assert h.hexdigest()==sha(v)
    Path(str(out)+'.sha256').write_text(sha(out)+'  '+name+'\n')
    print(name,out.stat().st_size,sha(out),flush=True)
    return out
ready=pack('exp97-ready.zip',{**{k:D/k for k in lock},'code97.json':code})
if '--metadata' in sys.argv:
    pack('exp97-metadata.zip',{('base/' if k=='beit3.spm' else 'inputs/')+k:v for k,v in mapping.items()})
with tempfile.TemporaryDirectory() as root:
    with zipfile.ZipFile(ready) as z:z.extractall(root)
    def check(*a):
        subprocess.run([sys.executable,'-B',*a],cwd=root,check=True,env=dict(os.environ,CUDA_VISIBLE_DEVICES=''))
    check('run97.py','check','--arm','R')
    # Exercise archiving on historical data only. Temporary files are never used as new results.
    check('-c',"""import pilot97,shutil
from pathlib import Path
shutil.copytree('reference','mock')
shutil.copyfile('reference/val10.pt','mock/model10.pt')
for name in ['mock.log','compare_mock_vs_reference.json','image_pass.json']:Path(name).write_text('{}')
pilot97.archive('mock')""")
print('package passed')
