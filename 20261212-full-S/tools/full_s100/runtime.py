import importlib.util
import json
import sys
import torch
from timm.models import create_model
from pathlib import Path
from train_auxiliary78 import seed_all,locate
from auxiliary_interface78 import AuxiliaryInterface78,stream_seed
from target_preserving_crop78 import TargetPreservingRandomSizeCrop
from runtime_state78 import file_sha,json_sha,tensor_sha

def build_runtime(spec_path, spec, paths, source, domain, arm):
    seed_all(stream_seed(domain,'initialization',0))
    sys.path.insert(0,str(source))
    loader_spec = importlib.util.spec_from_file_location('native_eval78',source/'eval.py')
    ev = importlib.util.module_from_spec(loader_spec); loader_spec.loader.exec_module(ev)
    from timm.models import create_model
    from datasets import build_dataset
    import datasets.transforms as native_transforms
    from utils.misc import collate_fn, mdetr_interpolate
    from utils.loss_utils import one_ref_loss, sigmoid_focal_loss, dice_loss
    from models.utils import load_model_and_may_interpolate
    args = ev.get_args_parser().parse_args(['--task','grounding'])
    for name,value in json.loads(paths['config'].read_text(encoding='utf-8')).items():
        if hasattr(args,name): setattr(args,name,value)
    args.data_root = str(locate(spec_path.parent,spec['data_root']))
    args.split_root = str(locate(spec_path.parent,spec['split_root']))
    args.sentencepiece_model = str(paths['spm'])
    args.frozen_backbone = False; args.enable_ref_mim = False; args.enable_ref_mlm = False
    args.distributed = False; args.world_size = 1; args.seed = domain
    if args.dataset != 'unc+' or args.imsize != 384 or args.model != 'beit3_base_patch16_384':
        raise ValueError('Unexpected native model/dataset configuration')
    if args.use_mask_loss or args.use_contrastive_loss or args.enable_dynamic_mim:
        raise ValueError('Unexpected extra loss enabled')
    if any(getattr(args,name,False) for name in ['enable_syntax_bias','enable_ptp_aux','enable_pair_sampling','enable_seg_mask','enable_mrefm','enable_mim_vts','enable_mlm_sts']):
        raise ValueError('Unexpected extra method enabled')
    if not args.use_regress_box or args.drop_path != .1:
        raise ValueError('Native regression/drop-path contract changed')
    if not (args.aug_crop and args.aug_scale and args.aug_translate) or args.aug_blur:
        raise ValueError('Unexpected augmentation configuration')
    for split in ['train','val']:
        if (Path(args.split_root)/args.dataset/(args.dataset+'_'+split+'.pth')).resolve() != paths[split+'_annotations'].resolve():
            raise ValueError('Dataset loader would read a different annotation file')
    if arm != 'O':
        native_crop = native_transforms.crop
        native_transforms.RandomSizeCrop = lambda lo,hi: TargetPreservingRandomSizeCrop(lo,hi,native_crop)
    model = create_model(args.model+'_grounding',sys_args=args,pretrained=False,
                         drop_path_rate=args.drop_path,vocab_size=args.vocab_size,
                         checkpoint_activations=args.checkpoint_activations)
    raw = torch.load(paths['init'],map_location='cpu',weights_only=False)['model']
    if not {k for k in model.state_dict() if k.startswith('beit3.')} <= set(raw):
        raise ValueError('Missing pretrained backbone keys')
    load_model_and_may_interpolate(str(paths['init']),model,args.model_key,args.model_prefix)
    for name,value in raw.items():
        if name in model.state_dict() and name != 'beit3.encoder.embed_positions.A.weight':
            if not torch.equal(value,model.state_dict()[name]):
                raise ValueError('Public initialization mismatch: '+name)
    del raw
    initial_backbone_sha = json_sha({k:tensor_sha(v) for k,v in model.beit3.state_dict().items()})
    model.auxiliary78 = AuxiliaryInterface78(arm)
    manifest = json.loads(paths['train_manifest'].read_text(encoding='utf-8'))
    train = build_dataset('train',args)
    selected = []
    for row in manifest:
        value = train.images[row['source_index']]
        if value[0] != row['image'] or value[3] != row['phrase']:
            raise ValueError('Train annotation lineage mismatch')
        selected.append(value)
    train.images = selected
    if len(train) != 120191 or len({r[0] for r in selected}) != 16992:
        raise ValueError('Wrong source exposure')
    image_pins = json.loads(paths['train_image_manifest'].read_text(encoding='utf-8'))
    if set(image_pins) != {r[0] for r in selected}:
        raise ValueError('Train image manifest is not the canonical16992 set')
    folder = Path(args.data_root)/'other/images/mscoco/images/train2014'
    for name,digest in image_pins.items():
        if file_sha(folder/name) != digest:
            raise ValueError('Recovered train image mismatch: '+name)
    model.cuda()
    return dict(model=model,args=args,train=train,manifest=manifest,collate_fn=collate_fn,
                interpolate=mdetr_interpolate,one_ref_loss=one_ref_loss,
                focal=sigmoid_focal_loss,dice=dice_loss,initial_backbone_sha=initial_backbone_sha)
