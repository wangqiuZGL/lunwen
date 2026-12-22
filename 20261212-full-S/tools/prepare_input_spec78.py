"""Verify recovered assets and produce an input spec, never a GPU admission."""
import argparse
import json
import os
from pathlib import Path
import torch
from runtime_state78 import file_sha, atomic_json
from train_auxiliary78 import INIT_SHA, TRAIN_MANIFEST_SHA, locate


def image_names(rows):
    names={row[0] for row in rows}
    if any(not isinstance(n,str) or Path(n).name != n or not n.startswith('COCO_train2014_')
           or not n.endswith('.jpg') for n in names):
        raise ValueError('Unexpected canonical COCO filename')
    return names


def prepare(source_map_path, pins_path, out, inventory_only=False):
    mapping=json.loads(source_map_path.read_text(encoding='utf-8'))
    pins=json.loads(pins_path.read_text(encoding='utf-8'))['inputs']
    required=set(pins)|{'init','proposal'}
    if required != set(mapping['files']):raise ValueError('Missing/unexpected logical source paths')
    paths={k:locate(source_map_path.parent,v).resolve() for k,v in mapping['files'].items()}
    observed={};missing_sources=[]
    for name in sorted(required):
        path=paths[name]
        if not path.is_file():
            missing_sources.append(name);continue
        info=dict(path=str(path),bytes=path.stat().st_size,sha256=file_sha(path))
        if name in pins and (info['bytes'] != pins[name]['bytes'] or info['sha256'] != pins[name]['sha256']):
            raise ValueError('Canonical recovered source bytes changed: '+name)
        if name == 'init' and (info['bytes'] != 554361985 or info['sha256'] != INIT_SHA):
            raise ValueError('Not the fixed public initialization')
        observed[name]=info
    lineage_required={'train_manifest','train_annotations','val_annotations','testA_annotations','testB_annotations','train_image_reference'}
    if not lineage_required <= set(observed):
        raise ValueError('Verified lineage sources required even for inventory mode')
    manifest=json.loads(paths['train_manifest'].read_text(encoding='utf-8'))
    if observed['train_manifest']['sha256'] != TRAIN_MANIFEST_SHA or len(manifest) != 24125:
        raise ValueError('Not the original20% query selection')
    # Annotation containers are read only for source IDs/name/phrase enumeration;
    # no model output, per-split metric, target editing or method selection occurs.
    train=torch.load(paths['train_annotations'],map_location='cpu',weights_only=False)
    selected=[]
    for row in manifest:
        actual=train[row['source_index']]
        if actual[0] != row['image'] or actual[3] != row['phrase']:
            raise ValueError('Canonical TRAIN lineage differs')
        selected.append(actual)
    train_names=image_names(selected)
    if len(train_names) != 3399:raise ValueError('Not original3399 images')
    eval_names=set();split_queries={}
    for split in ['val','testA','testB']:
        rows=torch.load(paths[split+'_annotations'],map_location='cpu',weights_only=False)
        split_queries[split]=len(rows);eval_names.update(image_names(rows))
    if train_names&eval_names:raise ValueError('Train/evaluation image overlap')
    reference=json.loads(paths['train_image_reference'].read_text(encoding='utf-8'))
    if set(reference) != train_names:raise ValueError('Historical3399 image reference differs')
    data_root=locate(source_map_path.parent,mapping['data_root']).resolve()
    split_root=locate(source_map_path.parent,mapping['split_root']).resolve()
    folder=data_root/'other/images/mscoco/images/train2014'
    missing_images=sorted(n for n in train_names|eval_names if not (folder/n).is_file())
    out.mkdir(parents=True,exist_ok=False)
    inventory=dict(status='inventory_only' if inventory_only else 'verification_in_progress',
        train_queries=24125,train_images=len(train_names),eval_unique_images=len(eval_names),
        split_queries=split_queries,train_image_names=sorted(train_names),
        eval_image_names=sorted(eval_names),missing_images=missing_images,
        missing_sources=missing_sources,verified_source_files=observed,
        scope='Source containers used for canonical filenames/lineage only. No benchmark scores, '
              'GT editing, model/GPU execution or admission. Inventory mode never writes input_spec.json.')
    atomic_json(out/'asset_inventory.json',inventory)
    if inventory_only:return inventory
    if missing_sources or missing_images:
        inventory['status']='incomplete_recovery_no_input_spec'
        atomic_json(out/'asset_inventory.json',inventory)
        raise FileNotFoundError('Incomplete recovery; inventory saved, no input spec or admission')
    runtime=locate(source_map_path.parent,mapping['runtime']).resolve()
    patch=json.loads((runtime/'runtime78_patch.json').read_text(encoding='utf-8'))
    runtime_hashes={p.relative_to(runtime).as_posix():file_sha(p) for p in runtime.rglob('*.py')}
    if runtime_hashes != patch['copied_python_sha256']:raise ValueError('Staged code changed')
    used_bpe=runtime/'models/vqkd/vqkd_teacher/clip/bpe_simple_vocab_16e6.txt.gz'
    if paths['clip_bpe'] != used_bpe.resolve():raise ValueError('BPE pin must name actual staged runtime asset')
    for split in ['train','val','testA','testB']:
        if paths[split+'_annotations'] != (split_root/'unc+'/('unc+_'+split+'.pth')).resolve():
            raise ValueError('Split loader would read a different annotation file')
    train_hashes={name:file_sha(folder/name) for name in sorted(train_names)}
    if train_hashes != reference:raise ValueError('Restored training JPEG bytes differ from historical3399')
    eval_hashes={name:file_sha(folder/name) for name in sorted(eval_names)}
    atomic_json(out/'train_image_manifest.json',train_hashes)
    atomic_json(out/'eval_image_manifest.json',eval_hashes)
    all_paths={**paths,'train_image_manifest':out/'train_image_manifest.json',
               'eval_image_manifest':out/'eval_image_manifest.json','canonical_pins':pins_path.resolve()}
    def relative(path):
        try:return os.path.relpath(str(path.resolve()),str(out.resolve()))
        except ValueError:return str(path.resolve())
    files={name:dict(path=relative(path),bytes=path.stat().st_size,sha256=file_sha(path))
           for name,path in all_paths.items()}
    spec=dict(schema='oneref78-inputs/v1',runtime=relative(runtime),data_root=relative(data_root),
              split_root=relative(split_root),files=files,
              scope='Verified inputs only; no code-review/resource/training admission')
    atomic_json(out/'input_spec.json',spec)
    inventory.update(status='complete_verified_inputs_not_admission',missing_images=[],missing_sources=[],
                     input_spec_sha256=file_sha(out/'input_spec.json'))
    atomic_json(out/'asset_inventory.json',inventory)
    return inventory


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--source-map',type=Path,required=True)
    parser.add_argument('--canonical-pins',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--inventory-only',action='store_true')
    args=parser.parse_args()
    result=prepare(args.source_map,args.canonical_pins,args.out,args.inventory_only)
    print(json.dumps({k:result[k] for k in ['status','train_queries','train_images','eval_unique_images','split_queries','missing_sources']}))
