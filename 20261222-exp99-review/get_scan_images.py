"""Only public COCO image files requested by the archived training-only scan."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
import json,hashlib,io,urllib.request,time
from PIL import Image
D=Path(__file__).resolve().parent
r=D.parent
dest=r.parent/'tmp'/'scan99-images'
def read(path,sha):
    data=path.read_bytes()
    assert hashlib.sha256(data).hexdigest()==sha
    return json.loads(data)
rgb=read(r/'20261218-full90/app/checks/rgb.json','1ca0c792d50b8ef12c054de197f4c8a9c5eca7774370a33951849e55170266ab')
pilot=set(read(r/'20261220-exp92/pilot.json','b87dcd41df316fe25bfd613822abc0496757a375f5f100a233b2c30e60d11e5f')['rows']['pilot'])
rows=read(r/'20261221-exp98/result/scan_rows.json','8e8c03d0e5fe2286f9371eb2d831ba86c3b288ca440c12ead4b67cd6a73a9d90')['rows']
ids=list(dict.fromkeys(x[0] for x in rows))
assert len(ids)==512 and len(rows)==2048 and all(x[1] in pilot for x in rows)
def check(data,i):
    with Image.open(io.BytesIO(data),formats=['JPEG']) as im:
        assert max(im.size)<=4096
        im=im.convert('RGB')
        assert hashlib.sha256(str(im.size).encode()+im.tobytes()).hexdigest()==rgb[str(i)]
def fetch(i):
    name=f'COCO_train2014_{i:012d}.jpg'
    p=dest/name
    local=r.parent/'tmp'/'cpu97'/name
    if local.is_file() or p.is_file():
        data=(p if p.is_file() else local).read_bytes()
        check(data,i)
        if not p.exists():p.write_bytes(data)
        return 0
    for attempt in range(3):
        try:
            root='https://s3.amazonaws.com/images.cocodataset.org/'
            url=root+('train2014/'+name if attempt!=1 else f'train2017/{i:012d}.jpg')
            with urllib.request.urlopen(url,timeout=18) as q:
                data=q.read(4000000)
                assert q.status==200 and len(data)<4000000
            check(data,i)
            tmp=p.with_suffix('.part')
            tmp.write_bytes(data)
            tmp.replace(p)
            return len(data)
        except Exception:
            if attempt==2:raise
            time.sleep(attempt+1)
if __name__=='__main__':
    if not __debug__:raise RuntimeError('Integrity checks require assertions')
    dest.mkdir(parents=True,exist_ok=True)
    size=0;bad=[]
    with ThreadPoolExecutor(8) as pool:
        work={pool.submit(fetch,i):i for i in ids}
        for j,t in enumerate(as_completed(work),1):
            try:size+=t.result()
            except Exception as e:bad.append((work[t],type(e).__name__))
            if j%32==0:print(j,'checked',len(bad),'failed',size,'received',flush=True)
    print('failures',bad)
    assert not bad
