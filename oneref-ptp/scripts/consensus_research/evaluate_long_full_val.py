"""One GPU evaluation job: fixed final long checkpoints and all view ablations.

No training, no test access, no threshold search, no best-checkpoint selection.
"""
import argparse
import hashlib
import importlib.util
import json
import math
import os
import sys
import time
import zipfile
from pathlib import Path

import torch
from torch.nn import functional as F

from cross_view_eval_rules import derive_variants
from run_spatial_readout_probe import iou_giou


CORE = ('beit3.', 'vision_head.', 'language_head.', 'visu_proj.', 'bbox_embed.')
ARMS = ('long_native21_seed42', 'long_anchored_quality21_seed42')


def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(8*1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()


def atomic_save(value, path):
    temporary = path.with_suffix(path.suffix+'.tmp')
    torch.save(value, temporary)
    os.replace(temporary, path)


def metrics(iou):
    return dict(acc50=float((iou >= .5).float().mean()*100),
                acc75=float((iou >= .75).float().mean()*100),
                box_miou=float(iou.mean()*100))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=Path('/hy-tmp/layerwise-20261127'))
    p.add_argument('--output', default='long_full_val22')
    p.add_argument('--seconds', type=int, default=1800)
    p.add_argument('--plan', action='store_true', help='Print fixed plan without filesystem/model/GPU access')
    p.add_argument('--preflight', action='store_true', help='Check local assets without loading a model or using GPU')
    a = p.parse_args()
    root = a.root
    relative = ['code/eval.py', 'code/utils/rec_refinement.py', 'probe_config.json',
                'baseline_model_only.pth', 'images.zip', 'verify_full13/manifest.json',
                'verify_full13/predictions.pt', 'confirm05/manifest.json']
    for arm in ARMS:
        relative.extend([arm+'/final_model.pt', arm+'/protocol.json'])
    plan = dict(root=str(root), output=a.output, split='val', expected_samples=10758,
                checkpoints=['original']+list(ARMS), required_files=relative,
                checkpoint_selection='Fixed final epoch30 only, no best checkpoint',
                forwards_per_model_per_sample=2, precision='FP32, no autocast',
                threshold=.02, agreement_iou=.5,
                scope='Development val; no test reads, training, or threshold selection')
    if a.plan:
        print(json.dumps(plan, indent=2))
        return
    missing = [s for s in relative if not (root/s).is_file()]
    split = root/'assets/splits/unc+/unc+_val.pth'
    if not split.is_file():
        missing.append(str(split.relative_to(root)))
    if missing:
        raise FileNotFoundError('Missing required assets: '+json.dumps(missing))
    training_protocols = {}
    for arm in ARMS:
        protocol = json.loads((root/arm/'protocol.json').read_text())
        expected_arm = 'native' if arm == ARMS[0] else 'anchored_quality'
        for key, value in dict(arm=expected_arm, seed=42, train=4096, batch=16,
                               freeze_epochs=10, finetune_epochs=20, smoke=False).items():
            if protocol.get(key) != value:
                raise RuntimeError('Unexpected archived training protocol '+arm+'/'+key)
        training_protocols[arm] = protocol
    for key in ('initialization', 'transforms', 'precision', 'freeze_head_lr',
                'finetune_head_lr', 'finetune_encoder_lr', 'weight_decay'):
        if training_protocols[ARMS[0]][key] != training_protocols[ARMS[1]][key]:
            raise RuntimeError('Training arms do not share protocol field '+key)
    plan['training_protocols'] = training_protocols
    if a.preflight:
        print(json.dumps(dict(plan=plan, status='assets_present',
                              cuda_initialized=False), indent=2))
        return
    if not torch.cuda.is_available():
        raise RuntimeError('GPU required for this evaluation; use --plan/--preflight offline')
    out = root/a.output
    out.mkdir(exist_ok=False)
    started = time.monotonic()
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    if hasattr(torch.backends.cuda.matmul, 'allow_tf32'):
        torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    sys.path.insert(0, str(root/'code'))
    spec = importlib.util.spec_from_file_location('long_full_eval', root/'code/eval.py')
    ev = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ev)
    args = ev.get_args_parser().parse_args(['--task', 'grounding'])
    for key, value in json.loads((root/'probe_config.json').read_text()).items():
        if hasattr(args, key):
            setattr(args, key, value)
    args.eval_model = str(root/'baseline_model_only.pth')
    args.output_dir = str(out)
    args.eval_set = 'val'
    args.batch_size = 16
    args.num_workers = 2
    args.distributed = False
    args.world_size = 1
    args.enable_syntax_bias = False
    args.enable_ptp_aux = False
    args.rec_refinement = 'none'
    (out/'protocol.json').write_text(json.dumps(plan, indent=2))
    for file in [Path(__file__), Path(__file__).with_name('cross_view_eval_rules.py')]:
        (out/file.name).write_bytes(file.read_bytes())

    def check_budget():
        if time.monotonic()-started > a.seconds:
            raise TimeoutError('Evaluation wall-clock budget exceeded; completed per-model caches remain saved')

    def run(args, model, unused_loader, device):
        from datasets import build_dataset
        from utils.misc import collate_fn
        from utils import rec_refinement as refinement
        from torch.utils.data import DataLoader
        initial = torch.load(args.eval_model, map_location='cpu')['model']
        original_cache = torch.load(root/'verify_full13/predictions.pt', map_location='cpu')
        ds = build_dataset('val', args)
        manifest = [dict(source_index=i, image=str(r[0]), phrase=str(r[3])) for i, r in enumerate(ds.images)]
        if len(manifest) != 10758 or manifest != json.loads((root/'verify_full13/manifest.json').read_text()):
            raise RuntimeError('Full-val ordering differs from archived original-model evaluation')
        (out/'manifest.json').write_text(json.dumps(manifest))
        development = json.loads((root/'confirm05/manifest.json').read_text())
        development_ids = torch.tensor([m['source_index'] for m in development])
        for m in development:
            if manifest[m['source_index']] != m:
                raise RuntimeError('Development manifest mismatch')
        image_dir = root/'assets/image_data/other/images/mscoco/images/train2014'
        image_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(root/'images.zip') as archive:
            members = {Path(n).name:n for n in archive.namelist() if n.endswith('.jpg')}
            for name in sorted({r['image'] for r in manifest}):
                if name != Path(name).name:
                    raise RuntimeError('Unsafe image basename')
                if not (image_dir/name).exists():
                    (image_dir/name).write_bytes(archive.read(members[name]))
        loader = DataLoader(ds, batch_size=16, shuffle=False, num_workers=2, collate_fn=collate_fn)
        summary = {}
        expected = {k for k in initial if k.startswith(CORE)}
        for name in ['original']+list(ARMS):
            check_budget()
            model.load_state_dict(initial, strict=True)
            checkpoint = None
            if name != 'original':
                cp = root/name/'final_model.pt'
                checkpoint = torch.load(cp, map_location='cpu')
                if checkpoint['epoch'] != 30 or set(checkpoint['state']) != expected:
                    raise RuntimeError('Wrong epoch or incomplete long-model core state: '+name)
                for key, value in checkpoint['state'].items():
                    if value.shape != initial[key].shape or not torch.isfinite(value).all():
                        raise RuntimeError('Invalid checkpoint tensor: '+key)
                incompatible = model.load_state_dict(checkpoint['state'], strict=False)
                if incompatible.unexpected_keys:
                    raise RuntimeError('Unexpected checkpoint keys')
                checkpoint_hash = sha256(cp)
            else:
                checkpoint_hash = sha256(Path(args.eval_model))
            model.eval().requires_grad_(False)
            captured, handles = {}, []
            for key in ('vision_head', 'language_head'):
                def capture(module, ins, output, key=key):
                    captured[key] = output.detach()
                handles.append(getattr(model, key).register_forward_hook(capture))
            def scores():
                return (F.normalize(captured['vision_head'], dim=-1)[:, 1:]*
                        F.normalize(captured['language_head'], dim=-1)[:, 0, None]).sum(-1)
            parts, targets = {}, []
            parity_error = 0.
            model_started = time.monotonic()
            try:
                with torch.no_grad():
                    for step, batch in enumerate(loader):
                        check_budget()
                        images, texts, gt = batch[:3]
                        images = images.to(device)
                        base = model(images.tensors, images.mask, texts)[0]
                        s0 = scores()
                        flipped = model(images.tensors.flip(-1), images.mask.flip(-1), texts)[0].clone()
                        flipped[:, 0] = 1-flipped[:, 0]
                        s1 = scores()
                        side = math.isqrt(s1.shape[-1])
                        s1 = s1.reshape(-1, side, side).flip(-1).flatten(1)
                        aligned_maps = torch.stack((s0, s1), 1)
                        derived = derive_variants(base, flipped, aligned_maps, images.mask, texts, refinement)
                        if step == 0:
                            deployed = refinement.choose_verified_box(base, flipped, aligned_maps, images.mask, texts)
                            parity_error = float((deployed-derived['pred']['both_maps_clipped']).abs().max())
                            if parity_error > 1e-6:
                                raise RuntimeError('Deployment rule parity failed')
                        flat = dict(derived['pred'])
                        flat.update({k:v for k,v in derived.items() if k != 'pred'})
                        for key, value in flat.items():
                            parts.setdefault(key, []).append(value.cpu())
                        targets.append(gt.cpu())
                        if step % 128 == 0:
                            print('EVAL', name, min((step+1)*16, len(ds)), time.monotonic()-model_started, flush=True)
            finally:
                for handle in handles:
                    handle.remove()
            values = {k:torch.cat(v) for k,v in parts.items()}
            gt = torch.cat(targets)
            if not torch.equal(gt, original_cache['target']):
                raise RuntimeError('Ground-truth order/coordinate replay mismatch')
            preds = {k:values[k] for k in derived['pred']}
            replay = (preds['original']-original_cache['pred']['original']).abs().max() if name == 'original' else (
                preds['original'][development_ids]-checkpoint['pred']).abs().max()
            if float(replay) > 1e-5:
                raise RuntimeError('Archived checkpoint predictions do not replay: '+name+' '+str(float(replay)))
            ious = {k:iou_giou(v, gt, evaluation=True)[0] for k,v in preds.items()}
            cache = dict(pred=preds, iou=ious, target=gt,
                         **{k:values[k] for k in ('score_advantage','agreement','skip','image_bounds')})
            atomic_save(cache, out/(name+'_predictions.pt'))
            summary[name] = dict(checkpoint_sha256=checkpoint_hash, epoch=0 if checkpoint is None else 30,
                                 replay_max_error=float(replay), deployment_parity_max_error=parity_error,
                                 metrics={k:metrics(v) for k,v in ious.items()},
                                 seconds=time.monotonic()-model_started)
            (out/'results.json').write_text(json.dumps(dict(status='in_progress', protocol=plan,
                                      results=summary, seconds=time.monotonic()-started), indent=2))
            print('MODEL_COMPLETED', name, json.dumps(summary[name]), flush=True)
            del values, parts, cache, preds, checkpoint
        (out/'results.json').write_text(json.dumps(dict(status='completed', protocol=plan,
                                  results=summary, seconds=time.monotonic()-started), indent=2))
        return summary['original']['metrics']['original']['acc50']/100
    ev.evaluate = run
    ev.main(args)


if __name__ == '__main__':
    main()
