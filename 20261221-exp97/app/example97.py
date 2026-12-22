"""Extract only four training rows for the memory-limited CPU preflight."""
from pathlib import Path
import json,hashlib
import sys
sys.path.insert(0,'..')
from stage97 import mapping
files={v.name:v for v in mapping.values() if v.suffix=='.json'}
import ast
pin=next(ast.literal_eval(x.value) for x in ast.parse(Path('data95.py').read_text()).body if isinstance(x,ast.Assign) and x.targets[0].id=='PIN')
assert set(files)==set(pin)
for k,p in files.items():
    assert hashlib.sha256(p.read_bytes()).hexdigest()==pin[k],k
plan=json.loads(Path('protocol96.json').read_bytes())
idx=json.loads(files['pilot.json'].read_bytes())['rows']['pilot']
train=json.loads(files['instances_nogoogle.json'].read_bytes())['train']
rows=[]
for v in plan['first_group']:
    assert v['row'] in idx
    r=train[v['row']]
    assert r['image_id']==v['id'] and r['expressions'][v['q']]==v['text']
    rows.append(r)
Path('train_example.json').write_text(json.dumps(rows))
print('5 input files verified, four training examples ready')
