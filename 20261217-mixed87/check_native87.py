"""CPU only: test native transforms/target/loss plumbing. No training."""
import ast,sys,types,json,tempfile,importlib.util
from pathlib import Path
from PIL import Image
import torch,torchvision
from pipeline87 import Mixed87,collate
from data87 import read,require,name,subset
from runtime_state78 import file_sha
from auxiliary_interface78 import AuxiliaryInterface78
from target_preserving_crop78 import TargetPreservingRandomSizeCrop
from ops87 import seed_all

@torch.no_grad()
def check(src,annotations,images):
    torch.set_num_threads(2)
    here=Path(__file__).resolve().parent
    pins=json.loads((here/'pins.json').read_text())['runtime_python_sha256']
    require({p.relative_to(src).as_posix():file_sha(p) for p in src.rglob('*.py')}==pins,'native pins')
    sys.path.insert(0,str(src))
    from utils.loss_utils import one_ref_loss
    spec=importlib.util.spec_from_file_location('native_transforms',src/'datasets/transforms.py')
    T=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(T)
    T.RandomSizeCrop=lambda a,b:TargetPreservingRandomSizeCrop(a,b,T.crop)
    # Read the pinned function alone to avoid importing the GPU model/tokenizer stack.
    node=next(n for n in ast.parse((src/'datasets/__init__.py').read_text(encoding='utf8')).body
              if isinstance(n,ast.FunctionDef) and n.name=='make_transforms')
    ns={'T':T}
    exec(compile(ast.Module(body=[node],type_ignores=[]),'native_transform','exec'),ns)
    cfg=types.SimpleNamespace(**json.loads((here/'config.json').read_text()))
    db=read(annotations)
    idx=json.loads((here/'audit/indices.json').read_text())['train']
    pilot=subset(db['train'],idx,20,87001)
    pairs=[(i,0) for i in pilot if db['train'][i]['image_id'] in (581839,581446)]
    require(len(pairs)>=4,'fixture images')
    with tempfile.TemporaryDirectory() as temp:
        folder=Path(temp) if images is None else images
        if images is None:
            for j,q in pairs:
                r=db['train'][j]
                Image.new('RGB',(r['width'],r['height'])).save(folder/name(r['image_id']))
        for stage in ['train','val']:
            boxes=[];areas=[]
            for supervision in ['box','mask']:
                seed_all(87001)
                data=Mixed87(db,'train',pairs,folder,ns['make_transforms'](cfg,stage),supervision)
                im,txt,t,m,wh,j,q=collate([data[i] for i in range(len(data))])
                require(im.tensors.shape==(len(data),3,384,384) and m.shape==(len(data),1,384,384),'collate')
                require((t[:,2:]>0).all() and m.sum()>0,'targets')
                boxes.append(t);areas.append(int(m.sum()))
                a=AuxiliaryInterface78('S')
                logits=a.mask_logits(torch.linspace(-1,1,576).repeat(len(t),1))
                loss=one_ref_loss(cfg,t,t,m,None,visu_sim=logits)
                require(all(torch.isfinite(v).all() for v in loss.values()) and 'loss_mrm_dice' in loss,'loss')
            require(torch.equal(*boxes) and areas[0]!=areas[1],'mask/data mismatch')
            print(stage,len(pairs),'real RGB' if images else 'blank RGB','real annotations',areas,'OK')
if __name__=='__main__':
    check(Path(sys.argv[1]).resolve(),Path(sys.argv[2]),Path(sys.argv[3]) if len(sys.argv)>3 else None)

