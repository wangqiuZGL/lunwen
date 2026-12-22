from pathlib import Path
from hashlib import sha256
import json,tarfile
base=Path('../20261218-full90/app')
out=Path('app')
for f in sorted(base.glob('*')):
 if f.suffix not in ('.py','.json') or not f.is_file():continue
 name=f.name.replace('90.py','91.py')
 if name in ('core91.py','backup91.py','start91.py'):continue
 if f.name.endswith('90.py') or f.name=='test87.py':
    s=f.read_text()
    for key in ['start90','backup90','core90','exp90','full90','experiment=90','/root/exp87']:
        s=s.replace(key,key[:-2]+'91')
    s=s.replace('ctx.warm,ctx.full=2,8','ctx.warm,ctx.full=10,20')
    s=s.replace("['warm1','warm2']+['full'+str(i) for i in range(1,9)]","[s+str(i+1) for s,n in [('warm',ctx.warm),('full',ctx.full)] for i in range(n)]")
    s=s.replace("    for job in workers:job.wait()", "    for job in workers:job.wait()")
    s=s.replace("            started=time.time()", """            require(shutil.disk_usage(root).free>5*2**30,'insufficient checkpoint space')
            print('BEGIN',stage,ep+1,lim,time.strftime('%F %T'),flush=True)
            started=time.time()""")
    if name=='core91.py':
        s='import shutil\n'+s
        s=s.replace('            print(record,flush=True)',"""            print('VALIDATED',time.strftime('%F %T'),record,flush=True)
            if stage=='full' and ep+1<=8:
                reference=json.loads((HERE/'reference90.json').read_text())[ep+1]
                require(reference['stage']=='full' and reference['epoch']==ep+1,'reference mismatch')
                print('COMPARE_90',ep+1,{k:round(byset[k]['acc50']-reference['val'][k]['acc50'],4) for k in VAL},flush=True)""")
    (out/name).write_bytes(s.encode())
 else:(out/name).write_bytes(f.read_bytes())
reference=(base.parent/'evidence/history.json').read_bytes()
Path('reference90.original.json').write_bytes(reference)
full90=[v for v in json.loads(reference) if v['stage']=='full']
assert [v['epoch'] for v in full90]==list(range(1,9))
(out/'reference90.json').write_bytes(json.dumps([None]+full90,indent=2).encode())
files=sorted(p for p in out.iterdir() if p.is_file())
Path('manifest').write_bytes(''.join(sha256(p.read_bytes()).hexdigest()+'  '+p.name+'\n' for p in files).encode())
with tarfile.open('code91.tar.gz','w:gz') as t:
 for p in files+[Path('manifest')]:t.add(p)

