if __name__ == "__main__": raise SystemExit("Archived OSS launcher disabled. Configure local storage first.")
"""Immutable per-epoch snapshot. Verified copy required before completion."""
import sys,subprocess,time,tarfile,os,shutil
from pathlib import Path
from runtime_state78 import file_sha,atomic_json
def files(out,label,best):
    names=['identity.json','probe.json','history.json','latest.pt',best]
    if label=='final':
        names+=['lock.json','heads.pt','heads_lock.json','val.json']
        names+=sorted(p.name for p in out.glob('select_*.pt'))
    if label=='release':
        names+=['lock.json','heads.pt','heads_lock.json','val.json','test.json']
        names+=sorted(p.name for p in out.glob('official_*.pt'))
    return names
def stage(out,label,best):
    folder=out.parent/(out.name+'_backup')/label
    folder.mkdir(parents=True,exist_ok=True)
    for f in files(out,label,best):
        dest=folder/f
        if not dest.exists():os.link(out/f,dest)
        elif file_sha(out/f)!=file_sha(dest):raise ValueError('snapshot drift '+f)
    return folder
def transfer(folder,remote):
    import fcntl
    lock=(folder.parent/'lock').open('w')
    fcntl.flock(lock,fcntl.LOCK_EX)
    receipt=folder/'verified.json'
    if receipt.exists():return
    target=remote+'/'+folder.name+'.tar'
    archive=Path('/hy-tmp')/('exp90_'+folder.parent.name+'_'+folder.name+'.tar')
    check=archive.with_suffix('.check')
    payload=sorted(p for p in folder.iterdir() if p.suffix in ('.pt','.json'))
    if not (folder/'latest.pt').is_file():raise ValueError('incomplete snapshot')
    with tarfile.open(archive,'w') as t:
        for p in payload:t.add(p,arcname=p.name)
    sha=file_sha(archive)
    for i in range(3):
        try:
            for a,b in [(archive,target),(target,check)]:
                subprocess.run(['oss','cp','-f',str(a),str(b)],timeout=600,check=True)
            if file_sha(check)!=sha:raise ValueError('OSS mismatch')
            atomic_json(receipt,dict(url=target,sha256=sha,files=[p.name for p in payload]))
            print('VERIFIED',target,sha,flush=True)
            for p in payload:
                if p.suffix=='.pt':p.unlink()
            archive.unlink()
            check.unlink()
            return
        except Exception as e:
            print(str(e),flush=True)
            if i==2:raise
            time.sleep(5)
if __name__=='__main__':transfer(Path(sys.argv[1]),sys.argv[2])


