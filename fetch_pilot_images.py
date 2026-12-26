"""Restore the selected COCO images and check their decoded pixels."""
import concurrent.futures
import hashlib
import io
import json
import time
from pathlib import Path

import requests
from PIL import Image


ROOT = Path(__file__).resolve().parent


def restore(item):
    key, (width, height, digest) = item
    name = 'COCO_train2014_%012d.jpg' % int(key)
    path = ROOT/'images'/name

    def check(raw):
        with Image.open(io.BytesIO(raw)) as pic:
            assert pic.size == (width, height)
            pixels = pic.convert('RGB').tobytes()
        return hashlib.sha256(str((width,height)).encode()+pixels).hexdigest()==digest

    if path.exists() and check(path.read_bytes()):
        return
    urls = (
        f'https://s3.us-east-1.amazonaws.com/images.cocodataset.org/train2014/{name}',
        f'https://s3.amazonaws.com/images.cocodataset.org/train2014/{name}',
        f'https://images.cocodataset.org/train2017/{int(key):012d}.jpg',
    )
    for attempt in range(6):
        try:
            response = requests.get(urls[attempt%len(urls)],timeout=(6,20))
            response.raise_for_status()
            assert check(response.content)
            tmp = path.with_suffix('.part')
            tmp.write_bytes(response.content)
            tmp.replace(path)
            return
        except (requests.RequestException, OSError, AssertionError):
            time.sleep(.25*(attempt+1))
    raise RuntimeError(f'Unable to verify {name}')


if __name__ == '__main__':
    assert __debug__
    (ROOT/'images').mkdir(exist_ok=True)
    registry = json.loads((ROOT/'images.json').read_bytes())
    with concurrent.futures.ThreadPoolExecutor(max_workers=48) as pool:
        pending = [pool.submit(restore,item) for item in registry.items()]
        for i, job in enumerate(concurrent.futures.as_completed(pending),1):
            job.result()
            if i%200==0 or i==len(pending):
                print(i,len(pending),flush=True)
