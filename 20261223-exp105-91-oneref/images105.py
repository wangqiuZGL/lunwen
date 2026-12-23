"""Python 3.8+, no GPU. Restore all pinned images for 91 split isolation; publish after RGB check."""
import argparse,hashlib,io,os,sys,threading,json,time,concurrent.futures as cf
from pathlib import Path
from PIL import Image
import requests
D=Path(__file__).resolve().parent
def digest(data):
    with Image.open(io.BytesIO(data)) as im:
        im=im.convert('RGB')
        return hashlib.sha256(str(im.size).encode()+im.tobytes()).hexdigest()
def name(i):return 'COCO_train2014_%012d.jpg'%int(i)
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--reverse',action='store_true')
    p.add_argument('--verify',action='store_true')
    p.add_argument('--workers',type=int,default=16)
    a=p.parse_args()
    store=D.parents[1]/'tmp/exp104/images' if a.reverse else D/'images'
    old=D.parents[1]/'tmp/exp103/images' if a.reverse else D.parent/'exp104/images'
    store.mkdir(parents=True,exist_ok=True)
    assert not a.reverse
    time.sleep(.5)
    raw=(D.parent/'exp103/data/checks/rgb.json').read_bytes()
    assert hashlib.sha256(raw).hexdigest()=='1ca0c792d50b8ef12c054de197f4c8a9c5eca7774370a33951849e55170266ab'
    reg=json.loads(raw)
    assert len(reg)==30956
    state=threading.local()
    def work(i):
        f=name(i)
        dest=store/f
        previous=old/f
        if previous.exists():
            if not dest.exists():os.link(previous,dest)
            if digest(dest.read_bytes())!=reg[i]:raise ValueError(f)
            return True
        if dest.exists():
            if digest(dest.read_bytes())!=reg[i]:raise ValueError(f)
            return True
        if a.verify:return False
        if not hasattr(state,'session'):state.session=requests.Session()
        endpoints=['s3.us-east-1.amazonaws.com','s3.amazonaws.com']
        if a.reverse:endpoints.reverse()
        for j in range(4):
            if dest.exists():return digest(dest.read_bytes())==reg[i]
            rel='train2014/'+f if j<2 else 'train2017/'+f[-16:]
            try:
                with state.session.get('https://'+endpoints[j%2]+'/images.cocodataset.org/'+rel,timeout=(6,18)) as r:
                    r.raise_for_status()
                    data=r.content
                if digest(data)!=reg[i]:continue
                tmp=dest.with_suffix('.part')
                tmp.write_bytes(data)
                tmp.replace(dest)
                return True
            except (ValueError,OSError):time.sleep(.5+j)
        return False
    todo=list(reg)
    if a.reverse:todo.reverse()
    bad=[]
    with cf.ThreadPoolExecutor(max_workers=a.workers) as pool:
        jobs={pool.submit(work,i):i for i in todo}
        for n,f in enumerate(cf.as_completed(jobs),1):
            if not f.result():bad.append(jobs[f])
            if n%500==0:print(time.ctime(),n,len(bad),flush=True)
    print('done',len(reg)-len(bad),'missing',len(bad),flush=True)
    if bad:raise RuntimeError(bad[:8])
if __name__=='__main__':
    if not __debug__:raise RuntimeError()
    main()
