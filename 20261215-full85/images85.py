import hashlib,json,zipfile,time
from pathlib import Path
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
p=Path('full_train_image_manifest.json')
assert sha(p)=='5ebcb10489f3a4ee7c3e08c244c7ed5b2da3348f87f87311f22b525896ab1eba'
files=json.loads(p.read_text())
assert len(files)==16992
assert set(files)=={r['image'] for r in json.loads(Path('full_train_manifest.json').read_text())}
assert not set(files)&set(json.loads(Path('../exp82/inputs/eval_image_manifest.json').read_text()))
folder=Path('../exp82/assets/image_data/other/images/mscoco/images/train2014')
needed={n for n in files if not (folder/n).exists()}
print('missing',len(needed))
with zipfile.ZipFile('mscoco2014.zip') as z:
    print(z.namelist()[:3])
    for info in z.infolist():
        name=Path(info.filename).name
        if name in needed:
            data=z.read(info)
            assert hashlib.sha256(data).hexdigest()==files[name]
            (folder/name).write_bytes(data)
            needed.remove(name)
assert not needed,len(needed)
for n,h in files.items():assert sha(folder/n)==h
Path('images.ok').write_text('16992 verified')
print('all training images verified')
