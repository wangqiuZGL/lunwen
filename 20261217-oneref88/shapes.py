import sys,os,json,torch
from pathlib import Path
root=Path('/root/exp87');here=root/'mixed87'
sys.path.insert(0,str(here))
import model87
torch.set_num_threads(1)
m=model87.build_runtime(dict(config=here/'config.json',init=root/'assets/beit3_base_indomain_patch16_224.pth',spm=root/'assets/beit3.spm'),root/'assets/OneRef-master',87001,'S')['model']
Path('runtime.json').write_text(json.dumps({k:list(v.shape) for k,v in m.state_dict().items()}))
