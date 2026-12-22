"""Host-memory fix for inference-only feature collection. Keep native run and identity intact."""
import os,sys,runpy
from pathlib import Path
root=Path('/root/exp87/mixed87')
assert Path.cwd()==root and sys.argv[1] in ('heads','val')
sys.path.insert(0,str(root))
import pipeline87
original=pipeline87.DataLoader
class StreamingLoader(original):
    def __init__(self,*args,**kwargs):
        assert kwargs.get('pin_memory') is True
        kwargs['pin_memory']=False
        super().__init__(*args,**kwargs)
    def __iter__(self):
        for i,b in enumerate(super().__iter__()):
            # Private CPU copies of small fields release the shared worker buffers.
            image,text,box,mask,wh,j,q=b
            if i%100==0:
                print('stream',i,len(self),next(k.strip() for k in open('/proc/self/status') if k.startswith('VmRSS')),flush=True)
            yield image,text,box.clone(),mask,wh.clone(),j.clone(),q.clone()
pipeline87.DataLoader=StreamingLoader
runpy.run_path(str(root/'run87.py'),run_name='__main__')

