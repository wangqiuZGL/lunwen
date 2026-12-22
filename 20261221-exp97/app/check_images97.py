"""Read only the train and validation images required by this pilot."""
import json,hashlib,time
from pathlib import Path
from PIL import Image
root=Path('images') if Path('images').is_dir() else Path('/root/exp91/images')
index=json.loads(Path('images96.json').read_bytes())
assert len(index)==7446
start=time.time()
for i,(key,digest) in enumerate(index.items(),1):
    p=root/('COCO_train2014_%012d.jpg'%int(key))
    with Image.open(p) as f:
        im=f.convert('RGB')
        assert hashlib.sha256(str(im.size).encode()+im.tobytes()).hexdigest()==digest,p
    if i%1000==0:print('verified',i,round(time.time()-start,1))
result=dict(checked=i,sha256=hashlib.sha256(Path('images96.json').read_bytes()).hexdigest())
Path('image_pass.json').write_text(json.dumps(result))
print(result)
