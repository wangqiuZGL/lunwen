if __name__ == "__main__": raise SystemExit("Archived OSS launcher disabled. Configure local storage first.")
"""Archive an owned run directory, upload, then issue a byte-bound receipt."""
import argparse
import json
import shutil
import subprocess
import tarfile
import time
from pathlib import Path
from runtime_state78 import atomic_json,file_sha


def snapshot_inputs(spec_path,out):
    """Preserve verified small input bytes and executed native Python sources."""
    spec_path,out=Path(spec_path).resolve(),Path(out)
    spec=json.loads(spec_path.read_text(encoding='utf-8'))
    destination=out/'input_snapshot';destination.mkdir()
    saved={};native={};complete=False
    def locate(value):
        path=Path(value)
        return path if path.is_absolute() else spec_path.parent/path
    try:
        for name,info in spec['files'].items():
            # The public initializer and JPEG assets retain their separate
            # historical OSS copies. Everything else in files is small input.
            if name=='init':continue
            source=locate(info['path']);target=destination/name/source.name
            target.parent.mkdir();shutil.copy2(source,target)
            if target.stat().st_size!=info['bytes'] or file_sha(target)!=info['sha256']:
                raise ValueError('Copied source input differs: '+name)
            saved[name]=dict(path=target.relative_to(out).as_posix(),bytes=info['bytes'],sha256=info['sha256'])
        runtime=locate(spec['runtime'])
        paths=list(runtime.rglob('*.py'))+[runtime/'runtime78_patch.json']
        for source in paths:
            relative=source.relative_to(runtime);target=destination/'native_runtime'/relative
            target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(source,target)
            native[relative.as_posix()]=dict(path=target.relative_to(out).as_posix(),sha256=file_sha(target))
        complete=True
    finally:
        atomic_json(destination/'snapshot_index.json',dict(status='complete' if complete else 'incomplete_keep_partial_bytes',
            files=saved,native_sources=native,external_initializer=spec['files']['init'],
            JPEG_assets='Preserved separately; original train/eval byte manifests included here'))
    return destination


def _verified_sample_exclusions(root):
    """Skip only the full sample whose actual archive/upload is already proven."""
    report_path=root/'actual_measurements.json';receipt_path=root/'temporary_backup_receipt.json'
    if not report_path.exists() or not receipt_path.exists():return set()
    report=json.loads(report_path.read_text(encoding='utf-8'))
    receipt=json.loads(receipt_path.read_text(encoding='utf-8'))
    archive=root/'temporary_checkpoint_payload.tar.gz'
    state=root/'temporary_checkpoint_payload/temporary_M.pth'
    if (report.get('status')!='completed_actual_gpu_preflight' or
        receipt.get('status')!='archive_uploaded_success200' or
        file_sha(receipt_path)!=report['checkpoint_backup_receipt_sha256'] or
        Path(receipt['archive']).resolve()!=archive.resolve() or
        archive.stat().st_size!=receipt['bytes'] or file_sha(archive)!=receipt['sha256'] or
        state.stat().st_size!=report['full']['checkpoint_bytes'] or file_sha(state)!=report['full']['checkpoint_sha256']):
        raise ValueError('Cannot exclude an unverified externally backed-up temporary sample')
    excluded={archive.relative_to(root).as_posix(),state.relative_to(root).as_posix()}
    atomic_json(root/'externally_backed_up_sample.json',dict(receipt=receipt,excluded=sorted(excluded),
        checkpoint_sha256=report['full']['checkpoint_sha256'],
        scope='Only this successfully uploaded sample omitted from duplicate record archive; all other partial/state/log files retained'))
    return excluded


def backed_up_sample_exclusions(root):
    try:return _verified_sample_exclusions(root)
    except (ValueError,KeyError,OSError,TypeError) as error:
        # A missing/corrupt sample proof must retain more bytes, never prevent
        # the final preservation attempt or silently omit unbacked-up state.
        atomic_json(root/'sample_exclusion_rejected.json',dict(error=repr(error),
            action='Retain all temporary state and archives in records backup'))
        return set()


def backup(root,archive,oss_cli,destination,receipt,exclude_backed_up_sample=False):
    root,archive,receipt=Path(root).resolve(),Path(archive).resolve(),Path(receipt).resolve()
    if not root.is_dir() or root in archive.parents or root in receipt.parents:
        raise ValueError('Archive/receipt must be outside the explicit existing run directory')
    if archive.exists() or receipt.exists():raise FileExistsError('Never overwrite a backup/receipt')
    if not destination.startswith('oss://ARCHIVE_DISABLED/') or not destination.endswith('.tar.gz'):
        raise ValueError('Only authorized experiment gzip destination is supported')
    # Do not follow any directory/file link outside the selected run tree.
    if any(p.is_symlink() for p in root.rglob('*')):raise ValueError('Refuse symlinks in experiment archive')
    started=time.time()
    excluded=backed_up_sample_exclusions(root) if exclude_backed_up_sample else set()
    def select(info):
        relative=Path(info.name).relative_to(root.name).as_posix()
        return None if relative in excluded else info
    with tarfile.open(str(archive),'w:gz',compresslevel=1,dereference=False) as handle:
        handle.add(str(root),arcname=root.name,recursive=True,filter=select)
    digest=file_sha(archive);size=archive.stat().st_size
    log=archive.with_suffix(archive.suffix+'.upload.log')
    with log.open('xb') as stream:
        result=subprocess.run([str(oss_cli),'cp',str(archive),destination],stdout=stream,
                              stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,check=False)
    output=log.read_text(encoding='utf-8',errors='replace')
    # CLI exit alone is insufficient. oss.exe/ossutil actual observed upload
    # success formats both include a successful request status200.
    import re
    success=result.returncode==0 and re.search(r'(?i)upload\s+success',output) and re.search(r'(?i)(?:status|code)[^\n\d]{0,24}200\b',output)
    if not success:raise RuntimeError('Upload success200 not verified; retain local archive and log')
    if archive.stat().st_size!=size or file_sha(archive)!=digest:raise RuntimeError('Archive changed during upload')
    record=dict(status='archive_uploaded_success200',destination=destination,bytes=size,sha256=digest,
        archive=str(archive),upload_log_sha256=file_sha(log),seconds=time.time()-started,
        scope='CLI upload success200 and stable local archive bytes; no remote re-download attestation')
    atomic_json(receipt,record)
    return record


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ['root','archive','oss-cli','receipt']:p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--destination',required=True)
    p.add_argument('--exclude-backed-up-sample',action='store_true')
    a=p.parse_args()
    print(json.dumps(backup(a.root,a.archive,a.oss_cli,a.destination,a.receipt,a.exclude_backed_up_sample)))

