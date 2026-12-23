"""Rebuild the original 91 pixel-isolated splits without drawing training batches."""
from pathlib import Path
import json,sys,os,hashlib
from concurrent.futures import ThreadPoolExecutor
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D/'app'))
def read(p):return json.loads(p.read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
if not __debug__:raise RuntimeError()
for f,h in read(D/'checks105.json').items():assert sha(D/f)==h,f
import data87
from data87 import audit,read as annotations
assert (D/'images.exit').read_text().strip()=='0'
assert len(list((D/'images').glob('*.jpg')))==30956
original=data87.pixel_groups
def parallel(folder,sizes):
    keys=sorted(sizes)
    def one(i):return original(folder,{i:sizes[i]})[i]
    with ThreadPoolExecutor(6) as pool:return dict(zip(keys,pool.map(one,keys)))
data87.pixel_groups=parallel
db=annotations(D/'app/inputs/instances_nogoogle.json')
idx,a=audit(db,D/'images')
assert a==read(D/'identity91.json')['audit'],[k for k,v in a.items() if read(D/'identity91.json')['audit'].get(k)!=v]
out=D/'verified'
out.mkdir(exist_ok=True)
(out/'indices.json').write_bytes(json.dumps(idx,sort_keys=True).encode())
(out/'audit.json').write_text(json.dumps(a,indent=2))
assert sha(out/'indices.json')==a['plan_sha']
print('MATCH 91',a['images_sha'],a['plan_sha'],a['filtered']['train'])
