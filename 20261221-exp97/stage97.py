"""Stage copies, never edit earlier experiments. No model downloads, GPU or training."""
from pathlib import Path
import json,shutil,hashlib
P=Path(__file__).resolve().parent
D=P/'app'
D.mkdir(exist_ok=True)
root=P.parent/'20261221-exp96'
load=lambda f:json.loads(f.read_bytes())
sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
src=root/'app'
ref=load(src/'code96.json')
assert sha(src/'code96.json')=='caafdd2ba7291b7afcc88fd167ccdbfd8497d43df0eb699ad45d994e42b6f45e'
for f in ('model95.py','model96.py','backbone95.py','edge95.py','geometry95.py','train.py','data95.py','helpers.py','scan.py','smoke.py','protocol96.json','images96.json'):
    assert sha(src/f)==ref[f],f
    shutil.copyfile(src/f,D/f)
results=root/'result'
record={name:h for h,name in [s.split() for s in (results/'final96.sha256').read_text().splitlines()]}
(D/'reference').mkdir(exist_ok=True)
for f,h in record.items():
    if f.startswith('P/') and f!='P/model10.pt':
        assert sha(results/f)==h,f
        shutil.copyfile(results/f,D/'reference'/Path(f).name)
assert sha(results/'P/model10.pt')==record['P/model10.pt']
# These input files already exist in the working directory and on the 96 instance.
A=P.parent/'20261218-full90/app'
I=P.parent/'20261220-exp92'
mapping={'assets/inputs/instances_nogoogle.json':A/'inputs/instances_nogoogle.json',
         'assets/checks/indices.json':A/'checks/indices.json','assets/checks/rgb.json':A/'checks/rgb.json',
         'pilot.json':I/'pilot.json','train_pairs.json':I/'train_pairs.json',
         'beit3.spm':P.parent/'20261220-exp95/evidence/beit3.spm'}
import ast
expected=next(ast.literal_eval(x.value) for x in ast.parse((D/'data95.py').read_text()).body if isinstance(x,ast.Assign) and x.targets[0].id=='PIN')
expected['beit3.spm']='6f5e2fefcf793761a76a6bfb8ad35489f9c203b25557673284b6d032f41043f4'
assert all(sha(f)==expected[f.name] for f in mapping.values())
if __name__=='__main__':
    print('baseline validation files and training inputs verified')
