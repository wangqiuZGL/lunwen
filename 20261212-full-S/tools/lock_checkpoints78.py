"""Freeze the predetermined completed panel before reading evaluation labels."""
import argparse
import json
import os
import shutil
import time
from pathlib import Path
from train_auxiliary78 import DOMAINS, ARMS, locate
from runtime_state78 import file_sha, json_sha, atomic_json


def freeze_checkpoint(source, destination, expected_sha):
    started=time.monotonic()
    if destination.exists():
        if file_sha(destination) != expected_sha:raise ValueError('Existing frozen checkpoint differs')
        return 'existing_matching_snapshot',time.monotonic()-started
    try:
        # Driver writes latest through atomic replacement, never in-place. A link
        # retains this old inode even when a resumed driver replaces latest.pth.
        os.link(str(source),str(destination))
        method='hardlink_driver_atomic_replace_contract'
    except OSError:
        with source.open('rb') as src,destination.open('xb') as dst:
            shutil.copyfileobj(src,dst,4*1024*1024);dst.flush();os.fsync(dst.fileno())
        method='copy_fsync'
    if file_sha(destination) != expected_sha:raise ValueError('Snapshot copy/link hash differs')
    return method,time.monotonic()-started


def lock_panel(phase_map_path, out, phase):
    if out.exists():raise FileExistsError('Never overwrite an existing evaluation lock')
    epoch=3 if phase == 'pilot' else 10
    expected={(780001,a) for a in ['N','M']} if phase == 'pilot' else {(d,a) for d in DOMAINS for a in ARMS}
    mapping=json.loads(phase_map_path.read_text(encoding='utf-8'))
    rows=mapping['checkpoints']
    if len(rows) != len(expected) or {(r['domain'],r['arm']) for r in rows} != expected:
        raise ValueError('Missing/duplicate/unexpected checkpoint in fixed panel')
    entries=[];domain_contracts={};normalized_contract=None
    for row in sorted(rows,key=lambda r:(r['domain'],r['arm'])):
        path=locate(phase_map_path.parent,row['checkpoint']).resolve()
        if path.name != 'latest.pth':raise ValueError('Only fixed-phase latest, never best-val checkpoints')
        status_path=path.parent/'status.json';protocol_path=path.parent/'protocol.json'
        status=json.loads(status_path.read_text(encoding='utf-8'))
        protocol=json.loads(protocol_path.read_text(encoding='utf-8'))
        if status['status'] != 'phase_trained_not_evaluated' or not status['no_dev_or_test_metrics']:
            raise ValueError('Phase did not finish before evaluation')
        if [h['epoch'] for h in status['history']] != list(range(1,epoch+1)) or any(
                h['queries'] != 24125 or h['updates'] != 754 for h in status['history']):
            raise ValueError('Incomplete fixed2+1/2+8 retained history')
        if (protocol['domain'],protocol['arm']) != (row['domain'],row['arm']):
            raise ValueError('Panel identity differs from actual driver protocol')
        common=protocol['common'];common_sha=json_sha(common)
        if common_sha != protocol['common_sha256']:raise ValueError('Protocol content/hash mismatch')
        previous=domain_contracts.setdefault(row['domain'],common_sha)
        if previous != common_sha:raise ValueError('Unequal within-domain source/budget/environment')
        normalized=dict(common);normalized.pop('domain')
        if normalized_contract is None:normalized_contract=json_sha(normalized)
        if json_sha(normalized) != normalized_contract:
            raise ValueError('Cross-domain source/environment changed; do not silently pool')
        started=time.monotonic();digest=file_sha(path);hash_seconds=time.monotonic()-started
        if digest != status['checkpoint_sha256']:raise ValueError('Actual checkpoint changed after phase success')
        frozen=path.parent/f'fixed_epoch{epoch}.pth'
        method,snapshot_seconds=freeze_checkpoint(path,frozen,digest)
        entries.append(dict(domain=row['domain'],arm=row['arm'],epoch=epoch,
            path=os.path.relpath(str(frozen),str(out.parent.resolve())),
            bytes=frozen.stat().st_size,sha256=digest,status_sha256=file_sha(status_path),
            protocol_sha256=file_sha(protocol_path),common_sha256=common_sha,
            snapshot_method=method,hash_seconds=hash_seconds,snapshot_seconds=snapshot_seconds))
    out.parent.mkdir(parents=True,exist_ok=True)
    locks=dict(status='all_required_checkpoints_locked_before_evaluation',phase=phase,
        locked_wall=time.time(),checkpoints=entries,
        creator_sha256=file_sha(Path(__file__)),source_map_sha256=file_sha(phase_map_path),
        contents_not_deserialized_by_locker=True,
        scope='All actual checkpoint bytes hashed and completed driver metadata checked. '
              'Each evaluator rechecks and deserializes its own model and fixed-epoch history. '
              'No evaluation annotation parsing, model forward, accuracy or GPU admission here.')
    atomic_json(out,locks)
    return locks


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--phase-map',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--phase',choices=('pilot','full'),required=True)
    args=parser.parse_args()
    result=lock_panel(args.phase_map,args.out,args.phase)
    print(json.dumps(dict(status=result['status'],phase=args.phase,models=len(result['checkpoints']))))
