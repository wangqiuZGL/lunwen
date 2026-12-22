"""Pinned public OneRef checkpoint, resumable byte ranges. No credentials."""
from pathlib import Path
import concurrent.futures as futures, time, hashlib, urllib.request, os, json, shutil
D=Path(__file__).resolve().parent
T=D.parents[1]/'tmp/mrefm102'
URL='https://huggingface.co/linhuixiao/OneRef/resolve/36424493c9d0b99904b4f029e71eba62c19b7e93/mrefm_pretrain_patch16_384/rec_mrefm_pretrain_base_patch16_384.pth'
SHA='b67def615ea60871940a9ee901237f1e4e2bb4fd9ab44eb87b54a46ba64dcc27'
SIZE=3345879165
CHUNK=16*1024*1024
DEST=T/'rec_mrefm_pretrain_base_patch16_384.pth'
def digest(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def get(start):
    end=min(SIZE,start+CHUNK)-1
    p=T/f'block-{start:010d}'
    if p.exists() and p.stat().st_size==end-start+1:return p
    for retry in range(5):
        try:
            req=urllib.request.Request(URL+f'?download=true&part={start}&retry={retry}',headers={'Range':f'bytes={start}-{end}','Accept-Encoding':'identity'})
            with urllib.request.urlopen(req,timeout=80) as resp:
                if resp.status!=206 or resp.headers.get('Content-Range')!=f'bytes {start}-{end}/{SIZE}':
                    raise ValueError((resp.status,resp.headers.get('Content-Range')))
                data=resp.read(CHUNK+1)
                assert len(data)==end-start+1
            p.with_suffix('.incomplete').write_bytes(data)
            p.with_suffix('.incomplete').replace(p)
            return p
        except Exception as ex:
            print(start,retry,type(ex).__name__,getattr(ex,'code',None),ex.args if type(ex)==ValueError else '',flush=True)
            if retry==4:raise RuntimeError('range failed') from None
            time.sleep(1+retry*2)
def main():
    T.mkdir(parents=True,exist_ok=True)
    if not DEST.exists():
        ix=list(range(0,SIZE,CHUNK))
        with futures.ThreadPoolExecutor(max_workers=7) as pool:
            pending=[pool.submit(get,i) for i in ix]
            for j,p in enumerate(futures.as_completed(pending),1):
                p.result()
                if j%10==0 or j<3:print(j,len(ix),time.ctime(),flush=True)
        tmp=DEST.with_suffix('.assembling')
        with tmp.open('wb') as out:
            for v in pending:
                with v.result().open('rb') as f:shutil.copyfileobj(f,out,1<<20)
        assert tmp.stat().st_size==SIZE and digest(tmp)==SHA
        tmp.replace(DEST)
        for v in pending:v.result().unlink()
    assert DEST.stat().st_size==SIZE and digest(DEST)==SHA
    (D/'checkpoint.json').write_text(json.dumps(dict(source=URL,bytes=SIZE,sha256=SHA),indent=2)+'\n')
    print('verified',SHA)
if __name__=='__main__':
    if not __debug__:raise ValueError('Assertions required')
    main()
