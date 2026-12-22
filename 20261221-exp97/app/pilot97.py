"""Linux GPU launcher. Single selected arm only. No network, no auto shutdown."""
from pathlib import Path
import argparse,subprocess,hashlib,sys,os,tarfile,json

def execute(args,log):
    with subprocess.Popen([sys.executable,'-u',*args],stdout=subprocess.PIPE,stderr=subprocess.STDOUT) as p:
        for line in p.stdout:
            log.write(line)
            sys.stdout.buffer.write(line)
            sys.stdout.buffer.flush()
    if p.returncode:raise subprocess.CalledProcessError(p.returncode,args)

def archive(arm):
    files=[Path(arm)/'model10.pt',Path(f'compare_{arm}_vs_reference.json'),Path(f'{arm}.log'),
           Path('code97.json'),Path('image_pass.json'),Path('protocol96.json'),Path('images96.json'),Path('valcat97.json'),Path('valwh97.json')]
    files+=sorted(Path(arm).glob('train*.json'))+sorted(Path(arm).glob('val*.*'))
    files+=sorted(Path('.').glob('*.py'))+sorted(Path('reference').glob('*'))
    assert all(f.is_file() for f in files)
    sums={f.as_posix():hashlib.sha256(f.read_bytes()).hexdigest() for f in files}
    name=Path(f'exp97-{arm}-final.tar.gz')
    tmp=Path(str(name)+'.tmp')
    manifest=Path(f'final97-{arm}.sha256')
    manifest.write_text(''.join(v+'  '+k+'\n' for k,v in sums.items()))
    with tarfile.open(tmp,'w:gz') as t:
        for f in files+[manifest]:t.add(f,arcname=f.as_posix())
    with tarfile.open(tmp,'r:gz') as t:
        for k,v in sums.items():
            assert hashlib.sha256(t.extractfile(k).read()).hexdigest()==v,k
    tmp.replace(name)
    Path(str(name)+'.sha256').write_text(hashlib.sha256(name.read_bytes()).hexdigest()+'  '+str(name)+'\n')
    print('verified',name)

if __name__=='__main__':
    import fcntl
    if not __debug__:raise RuntimeError('assertions required')
    parser=argparse.ArgumentParser()
    parser.add_argument('--arm',choices=['R','S','D','Q','U'],required=True)
    arm=parser.parse_args().arm
    os.chdir(Path(__file__).resolve().parent)
    os.environ.update(OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
    with open('pilot97.lock','a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        status=Path(arm+'.exit')
        if status.exists() and status.read_text().strip()=='0':sys.exit('completed already')
        status.write_text('running')
        try:
            with open(arm+'.log','ab',buffering=0) as log:
                execute(['run97.py','train','--arm',arm],log)
                execute(['compare97.py',arm],log)
            archive(arm)
        except BaseException:
            status.write_text('1')
            raise
        status.write_text('0')
