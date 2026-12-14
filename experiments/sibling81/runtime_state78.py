"""Portable, explicit checkpoint and provenance primitives for experiment78."""
import hashlib
import json
import os
import random
import time
from pathlib import Path
import numpy as np
import torch


def file_sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(4*1024*1024), b''):
            digest.update(block)
    return digest.hexdigest()


def json_sha(value):
    data = json.dumps(value, sort_keys=True, separators=(',', ':'),
                      ensure_ascii=False, allow_nan=False).encode('utf-8')
    return hashlib.sha256(data).hexdigest()


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix+'.tmp')
    with temporary.open('w', encoding='utf-8', newline='\n') as handle:
        json.dump(value, handle, indent=2, ensure_ascii=False, allow_nan=False)
        handle.flush(); os.fsync(handle.fileno())
    os.replace(str(temporary), str(path))


def cpu_tree(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {k:cpu_tree(v) for k,v in value.items()}
    if isinstance(value, tuple):
        return tuple(cpu_tree(v) for v in value)
    if isinstance(value, list):
        return [cpu_tree(v) for v in value]
    return value


def atomic_checkpoint(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix+'.tmp')
    with temporary.open('wb') as handle:
        torch.save(cpu_tree(value), handle)
        handle.flush(); os.fsync(handle.fileno())
    os.replace(str(temporary), str(path))


def rng_snapshot():
    return dict(python=random.getstate(), numpy=np.random.get_state(),
                torch_cpu=torch.get_rng_state(),
                torch_cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None)


def restore_rng(state):
    random.setstate(state['python']); np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch_cpu'])
    if state['torch_cuda'] is not None:
        if not torch.cuda.is_available():
            raise RuntimeError('Cannot restore CUDA checkpoint without CUDA')
        torch.cuda.set_rng_state_all(state['torch_cuda'])


def tensor_sha(tensor):
    value = tensor.detach().cpu().contiguous()
    digest = hashlib.sha256()
    digest.update(str(value.dtype).encode()); digest.update(str(tuple(value.shape)).encode())
    digest.update(value.reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def input_digest(image, texts, target, obj_mask):
    return json_sha(dict(image=tensor_sha(image.tensors), pad=tensor_sha(image.mask),
                         texts=list(texts), target=tensor_sha(target), obj_mask=tensor_sha(obj_mask)))


def append_jsonl(path, value):
    with Path(path).open('a', encoding='utf-8', newline='\n') as handle:
        handle.write(json.dumps(value, ensure_ascii=False, allow_nan=False)+'\n')
        handle.flush(); os.fsync(handle.fileno())


def reconcile_journal(path, expected_count):
    """Preserve any uncommitted suffix before restoring checkpoint-aligned log."""
    path = Path(path)
    if expected_count < 0:
        raise ValueError('Negative checkpoint journal length')
    lines = path.read_text(encoding='utf-8').splitlines() if path.exists() else []
    if len(lines) < expected_count:
        raise RuntimeError('Checkpoint is ahead of durable provenance journal')
    prefix = [json.loads(line) for line in lines[:expected_count]]
    suffix = lines[expected_count:]
    valid = 0
    for line in suffix:
        try:
            json.loads(line)
            valid += 1
        except json.JSONDecodeError:
            pass
    recovery = dict(orphan_records=len(suffix), valid_json_records=valid,
                    partial_or_invalid_records=len(suffix)-valid, preserved_suffix=None)
    if suffix:
        preserved = path.with_name(path.name+'.orphan-'+str(time.time_ns()))
        with preserved.open('w', encoding='utf-8', newline='\n') as handle:
            handle.write('\n'.join(suffix)+'\n')
            handle.flush(); os.fsync(handle.fileno())
        recovery['preserved_suffix'] = str(preserved)
        temporary = path.with_suffix(path.suffix+'.tmp')
        with temporary.open('w', encoding='utf-8', newline='\n') as handle:
            if expected_count:
                handle.write('\n'.join(lines[:expected_count])+'\n')
            handle.flush(); os.fsync(handle.fileno())
        os.replace(str(temporary), str(path))
    return prefix, recovery
