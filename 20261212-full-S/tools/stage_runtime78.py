"""Stage an isolated runtime copy with one explicit pooling interface call."""
import argparse
import ast
import difflib
import hashlib
import json
import shutil
from pathlib import Path

NATIVE_SITE = 'visu_token_similarity.softmax(dim=-1).unsqueeze(-1).repeat(1, 1, visu_src.shape[-1])'
PATCHED_SITE = 'self.auxiliary78.pool_weights(visu_token_similarity).unsqueeze(-1).repeat(1, 1, visu_src.shape[-1])'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def patch_model_text(text):
    if text.count(NATIVE_SITE) != 1 or PATCHED_SITE in text:
        raise ValueError('Expected exactly one original pooling site, no prior78 patch')
    patched = text.replace(NATIVE_SITE, PATCHED_SITE, 1)
    ast.parse(patched)
    return patched


def stage(source, destination, pins_path):
    source, destination = source.resolve(), destination.resolve()
    if destination.exists() or destination == source or source in destination.parents:
        raise ValueError('Destination must be a new directory outside the saved source')
    pins = json.loads(pins_path.read_text(encoding='utf-8'))
    python_files = sorted(source.rglob('*.py'))
    if not python_files:
        raise ValueError('No source runtime files')
    source_hashes = {}
    for path in python_files:
        name = path.relative_to(source).as_posix()
        value = sha(path)
        if pins.get(name) != value:
            raise ValueError(f'Native runtime hash mismatch: {name}')
        source_hashes[name] = value
    model_path = source/'models/OneRef_model.py'
    original = model_path.read_text(encoding='utf-8')
    modified = patch_model_text(original)
    shutil.copytree(source, destination, ignore=shutil.ignore_patterns('__pycache__', '.git'))
    target = destination/'models/OneRef_model.py'
    with target.open('w', encoding='utf-8', newline='\n') as handle:
        handle.write(modified)
    # Re-read and bind actual copied bytes, rather than trust the text transform.
    ast.parse(target.read_text(encoding='utf-8'))
    receipt = dict(source=str(source), destination=str(destination),
                   source_python_sha256=source_hashes,
                   copied_python_sha256={p.relative_to(destination).as_posix():sha(p)
                                         for p in sorted(destination.rglob('*.py'))},
                   patch_scope='One pooling expression only. Driver must register model.auxiliary78 '
                               'before any forward; no raw-score output or loss path change here.',
                   actual_model_forward_verified=False)
    (destination/'runtime78_patch.json').write_text(json.dumps(receipt,indent=2),encoding='utf-8')
    diff = ''.join(difflib.unified_diff(original.splitlines(True),modified.splitlines(True),
                                      fromfile='native/models/OneRef_model.py',
                                      tofile='staged78/models/OneRef_model.py'))
    (destination/'runtime78.patch').write_text(diff,encoding='utf-8')
    for name, expected in source_hashes.items():
        if sha(source/name) != expected:
            raise AssertionError('Saved native source changed during staging')
    return receipt


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--destination', type=Path, required=True)
    parser.add_argument('--pins', type=Path, required=True)
    args = parser.parse_args()
    receipt = stage(args.source,args.destination,args.pins)
    print(json.dumps(dict(status='staged_not_executed', files=len(receipt['source_python_sha256']),
                          destination=receipt['destination'])))
