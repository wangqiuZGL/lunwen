"""Use existing images, optionally fill missing public COCO files and verify decoded RGB."""
from pathlib import Path
import argparse,hashlib,json,io,os,time,threading,concurrent.futures
from PIL import Image
def rgb(raw):
    with Image.open(io.BytesIO(raw)) as source:
        im=source.convert('RGB')
        return hashlib.sha256(str(im.size).encode()+im.tobytes()).hexdigest()
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,default=Path.cwd())
    parser.add_argument('--local',type=Path)
    parser.add_argument('--fetch',action='store_true')
    parser.add_argument('--limit',type=int)
    args=parser.parse_args()
    root=args.root.resolve()
    index=root/'app/images96.json'
    assert hashlib.sha256(index.read_bytes()).hexdigest()=='67914225ebb78415f78ee7d785b414390a2b06eb6a0757120b8be859ceac8647'
    registry=json.loads(index.read_bytes())
    dest=root/'images'
    dest.mkdir(exist_ok=True)
    targets={('COCO_train2014_%012d.jpg'%int(i)):value for i,value in registry.items()}
    def save(name,data):
        if rgb(data)!=targets[name]:raise ValueError('RGB digest')
        p=dest/name
        tmp=p.with_suffix('.part')
        tmp.write_bytes(data)
        tmp.replace(p)
    missing=set(targets)
    for name in targets:
        p=dest/name
        if p.exists():
            if rgb(p.read_bytes())!=targets[name]:raise ValueError(name)
            missing.remove(name)
    if missing and args.local:
        for folder,_,files in os.walk(args.local):
            for name in missing.intersection(files):
                raw=(Path(folder)/name).read_bytes()
                if rgb(raw)==targets[name]:
                    save(name,raw)
                    missing.remove(name)
    print('existing',len(targets)-len(missing),'missing',len(missing),flush=True)
    sessions=threading.local()
    def download(name):
        import requests
        if not hasattr(sessions,'http'):
            sessions.http=requests.Session()
        for retry in range(4):
            rel='train2014/'+name if retry%2==0 else 'train2017/'+name[-16:]
            try:
                with sessions.http.get('https://s3.amazonaws.com/images.cocodataset.org/'+rel,timeout=18) as resp:
                    resp.raise_for_status()
                    data=resp.content
                save(name,data)
                return name
            except (ValueError,OSError):time.sleep(1+retry)
        return None
    if args.fetch:
        with concurrent.futures.ThreadPoolExecutor(max_workers=14) as pool:
            futures=[pool.submit(download,name) for name in sorted(missing)[:args.limit]]
            for j,f in enumerate(concurrent.futures.as_completed(futures),1):
                name=f.result()
                if name:missing.remove(name)
                if j%250==0:print('remaining',len(missing),flush=True)
    print('verified',len(targets)-len(missing),'pending',len(missing))
    if missing and args.limit is None:raise SystemExit(2)
if __name__=='__main__':
    if not __debug__:raise RuntimeError('assertions required')
    main()
