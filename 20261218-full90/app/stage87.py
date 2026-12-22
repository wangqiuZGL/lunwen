"""CPU staging on a machine with the existing COCO archive. No network or training."""
import argparse,json,zipfile,os,shutil
from pathlib import Path
from data87 import read,audit,SPLITS,name,require
from runtime_state78 import file_sha
def stage(src,db,folder):
    folder.mkdir(parents=True,exist_ok=True)
    files={name(r['image_id']) for k in SPLITS for r in db[k]}
    with zipfile.ZipFile(src) as z:
        members={i.filename:i for i in z.infolist()}
        for f in sorted(files):
            m=members['train2014/'+f]
            require(0<m.file_size<50000000,'invalid image size')
            target=folder/f
            data=z.read(m)
            if target.exists():
                require(target.read_bytes()==data,'conflicting image '+str(target))
            else:
                tmp=target.with_suffix('.part')
                tmp.write_bytes(data)
                os.replace(tmp,target)
    return len(files)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('annotations',type=Path)
    p.add_argument('zip',type=Path)
    p.add_argument('folder',type=Path)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    db=read(a.annotations)
    print('staged',stage(a.zip,db,a.folder))
    plan,checks=audit(db,a.folder)
    checks['archive_sha256']=file_sha(a.zip)
    a.output.mkdir(exist_ok=False,parents=True)
    (a.output/'indices.json').write_text(json.dumps(plan,sort_keys=True))
    (a.output/'audit.json').write_text(json.dumps(checks,indent=2))
    print(checks['filtered'])

