import sys,runpy
sys.path.insert(0,'/root/exp91/app')
import data87
from concurrent.futures import ThreadPoolExecutor
original=data87.pixel_groups
def parallel(folder,sizes):
    def item(i):
        return original(folder,{i:sizes[i]})[i]
    keys=sorted(sizes)
    with ThreadPoolExecutor(6) as pool:
        return dict(zip(keys,pool.map(item,keys)))
data87.pixel_groups=parallel
runpy.run_path('stage87.py',run_name='__main__')

import json,pathlib
audit=pathlib.Path('../verified/audit.json')
data=json.loads(audit.read_text())
pathlib.Path('../archive.sha256').write_text(data.pop('archive_sha256'))
audit.write_text(json.dumps(data,indent=2))
