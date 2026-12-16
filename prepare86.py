from pathlib import Path
import torch,json,hashlib,zipfile
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def dump(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False))
base=Path('../exp82').resolve()
splits=Path('ref_data_shuffled/single_dataset').resolve()
folder=Path('data/other/images/mscoco/images/train2014').resolve()
folder.mkdir(parents=True,exist_ok=True)
config=json.loads((base/'assets/config/probe_config.json').read_text())
config['dataset']='unc'
dump('config.json',config)
paths=dict(config=Path('config.json'),spm=base/'assets/spm/beit3.spm',init=Path('beit3_base_indomain_patch16_224.pth'))
assert sha(paths['init'])=='6bd34b5c94c5eb8f887756db0ac6c65e0a8ecc8d55fb08e3099e8f55838c1818'
seen=set()
with zipfile.ZipFile('../exp85/mscoco2014.zip') as z:
 for k,n in dict(train=120624,val=10834,testA=5657,testB=5095).items():
    p=splits/'unc'/('unc_'+k+'.pth')
    paths[k+'_annotations']=p
    rows=torch.load(p)
    names=set(r[0] for r in rows)
    print(k,len(rows),len(names),len(seen&names),flush=True)
    assert len(rows)==n and not seen&names
    seen.update(names)
    for name in names:
        f=folder/name
        if not f.exists():f.write_bytes(z.read('train2014/'+name))
    if k=='train':
        dump('full_train_manifest.json',[dict(source_index=i,image=r[0],phrase=r[3]) for i,r in enumerate(rows)])
        train=names
for key,names in [('train',train),('eval',seen-train)]:
 p=Path(key+'_image_manifest.json')
 dump(p,{n:sha(folder/n) for n in sorted(names)})
 paths[key+'_image_manifest']=p
paths['train_manifest']=Path('full_train_manifest.json')
dump('spec.json',dict(runtime=str(base/'runtime/OneRef-master'),data_root=str(Path('data').resolve()),split_root=str(splits),files={k:dict(path=str(p.resolve()),bytes=p.stat().st_size,sha256=sha(p)) for k,p in paths.items()}))
print('READY')
