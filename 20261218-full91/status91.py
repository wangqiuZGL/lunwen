from pathlib import Path
import json,datetime,shutil,subprocess
root=Path('/root/exp91')
out=root/'full91_S'
bak=root/'full91_S_backup'
print(datetime.datetime.now(), 'free GB', *(round(shutil.disk_usage(p).free/2**30,1) for p in [root,'/hy-tmp']),flush=True)
subprocess.run(['nvidia-smi','--query-gpu=utilization.gpu,memory.used,power.draw','--format=csv,noheader'])
for name in ['queue','release']:
    p=root/(name+'.log')
    if p.exists() and p.stat().st_size:print(name,p.read_bytes()[-175:].decode(errors='replace').strip())
    p=root/(name+'.exit')
    if p.exists():print(name,'exit',p.read_text().strip())
if (out/'history.json').exists():
    h=json.loads((out/'history.json').read_text())
    best=max([e for e in h if e['stage']==h[-1]['stage']],key=lambda e:e['score'])
    print('done',len(h),'of 30','best',best['stage'],best['epoch'],round(best['score'],4),'last',round(h[-1]['score'],4),'sec',round(h[-1]['seconds']))
    print('OSS milestones',{x:any((bak/x/f).exists() for f in ['uploaded.json','verified.json']) for x in ('warm10','full20')})
