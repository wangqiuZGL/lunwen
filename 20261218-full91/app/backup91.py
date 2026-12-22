if __name__ == "__main__": raise SystemExit("Archived OSS launcher disabled. Configure local storage first.")
"""Two milestone uploads only. Never download an OSS object."""
import sys,subprocess,tarfile,os,json
from pathlib import Path
from runtime_state78 import file_sha,atomic_json

MILESTONES=('warm10','full20')

def sent(folder):
    return any((folder/n).is_file() for n in ('uploaded.json','verified.json'))

def files(out,label,best):
    names=['identity.json','probe.json','history.json','latest.pt']
    # A better model from an earlier epoch stays on the instance.
    if best.replace('_','').replace('.pt','')==label:names.append(best)
    return names

def stage(out,label,best):
    folder=out.parent/(out.name+'_backup')/label
    folder.mkdir(parents=True,exist_ok=True)
    for f in files(out,label,best):
        dest=folder/f
        if not dest.exists():os.link(out/f,dest)
        elif file_sha(out/f)!=file_sha(dest):raise ValueError('snapshot drift '+f)
    return folder
def upload(folder,remote,tmp):
    if folder.name not in MILESTONES:
        raise ValueError('not a milestone')
    if sent(folder):return
    h=json.loads((folder/'history.json').read_text())
    expected=[(s,i+1) for s,n in [('warm',10),('full',20)] for i in range(n)]
    if [(v['stage'],v['epoch']) for v in h]!=expected[:10 if folder.name=='warm10' else 30]:
        raise ValueError('incorrect checkpoint history')
    best=max((v for v in h if v['stage']==h[-1]['stage']),key=lambda v:v['score'])
    model=best['stage']+'_'+str(best['epoch'])+'.pt'
    payload=[folder/n for n in files(folder,folder.name,model)]
    if any(not p.is_file() or p.is_symlink() for p in payload) or (folder/model in payload and file_sha(folder/model)!=best['sha256']):
        raise ValueError('incomplete snapshot')
    target=remote+'/'+folder.name+'.tar'
    archive=tmp/('exp91_'+folder.parent.name+'_'+folder.name+'.tar')
    with tarfile.open(archive,'w') as t:
        for p in payload:t.add(p,arcname=p.name)
    sha=file_sha(archive)
    subprocess.run(['oss','cp','-f',str(archive),target],timeout=900,check=True)
    atomic_json(folder/'uploaded.json',dict(url=target,local_sha256=sha,bytes=archive.stat().st_size,
        files=[p.name for p in payload],verification='upload exit code only, no download'))
    archive.unlink()
    for p in payload:
        if p.suffix=='.pt':p.unlink()

def transfer(folder,remote):
    import fcntl
    with (folder.parent/'lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        upload(folder,remote,Path('/hy-tmp'))

if __name__=='__main__':transfer(Path(sys.argv[1]),sys.argv[2])

