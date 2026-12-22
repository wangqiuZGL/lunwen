if __name__ == "__main__": raise SystemExit("Archived OSS launcher disabled. Configure local storage first.")
"""One bounded full-S run, backed up on completion/failure; no retries."""
import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path
from runtime_state78 import atomic_json,file_sha
from process_deadline78 import run_bounded
from backup_auxiliary78 import snapshot_inputs

def main():
    p=argparse.ArgumentParser()
    for k in ['root','spec','review','oss-cli']:p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--resume',action='store_true')
    a=p.parse_args();r=a.root.resolve();directory=r/'full_s100_20261212';directory.mkdir(exist_ok=True)
    review=json.loads(a.review.read_text());assert review.get('full_s100_training_code_admission') and not review.get('blocking')
    for name,h in review['source_sha256'].items():
        if file_sha(r/name)!=h:raise ValueError('Reviewed source mismatch '+name)
    if (directory/'run_manifest.json').exists() and not a.resume:raise FileExistsError('No automatic retry or replacement')
    if a.resume and not (directory/'training/latest.pth').is_file():raise ValueError('No owned latest checkpoint to resume')
    if shutil.disk_usage(r).free<12*1024**3:raise ValueError('Insufficient safe disk reserve')
    if subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True).strip():raise ValueError('GPU already in use')
    stop={'value':False}
    def halt(n,f):stop['value']=True
    signal.signal(signal.SIGTERM,halt);signal.signal(signal.SIGINT,halt)
    episode=str(time.time_ns());smoke_dir=directory/('smoke_resume_'+episode if a.resume else 'smoke')
    backup_name='full_s100_20261212'+('_resume_'+episode if a.resume else '')
    def preserve(source,target):
        target.parent.mkdir(parents=True,exist_ok=True)
        if target.exists():
            if file_sha(source)!=file_sha(target):raise ValueError('Preserved bytes changed '+str(target))
        else:shutil.copy2(source,target)
    preserve(a.spec,directory/'input_spec.json');preserve(a.review,directory/'code_review.json')
    for name in review['source_sha256']:preserve(r/name,directory/'sources'/name)
    if not a.resume:snapshot_inputs(a.spec,directory)
    elif (directory/'terminal.json').exists():shutil.copy2(directory/'terminal.json',directory/('terminal_before_resume_'+episode+'.json'))
    manifest=directory/('resume_manifest_'+episode+'.json' if a.resume else 'run_manifest.json')
    atomic_json(manifest,dict(review_sha256=file_sha(a.review),spec_sha256=file_sha(a.spec),started_wall=time.time(),training_started=False,explicit_resume=a.resume))
    error=None;backup_error=None;backup_reserve=1800
    try:
        run_bounded([sys.executable,'-m','full_s100.smoke','--spec',a.spec,'--out',smoke_dir],directory/('smoke_'+episode+'.log'),directory/'events.jsonl',time.time()+900,stop=lambda:stop['value'])
        smoke=json.loads((smoke_dir/'smoke.json').read_text());assert smoke['status']=='actual_full_s100_smoke_passed'
        temporary_archive=r/(backup_name+'.smoke_payload.tar.gz');temporary_receipt=directory/('smoke_backup_'+episode+'.json')
        run_bounded([sys.executable,r/'tools/backup_auxiliary78.py','--root',smoke_dir,'--archive',temporary_archive,
            '--receipt',temporary_receipt,'--oss-cli',a.oss_cli,'--destination','oss://ARCHIVE_DISABLED/'+backup_name+'.smoke_payload.tar.gz'],
            directory/('smoke_upload_'+episode+'.log'),directory/'events.jsonl',time.time()+1200,stop=lambda:stop['value'])
        receipt=json.loads(temporary_receipt.read_text());sample=smoke_dir/'DISCARDED_smoke_checkpoint.pth'
        if (receipt['status']!='archive_uploaded_success200' or file_sha(temporary_archive)!=receipt['sha256'] or
            temporary_archive.stat().st_size!=receipt['bytes'] or file_sha(sample)!=smoke['measurements']['checkpoint']['sha256']):raise ValueError('Actual smoke backup not verified')
        # Only these owned, discarded and now durably backed temporary bytes.
        atomic_json(directory/('discarded_smoke_cache_'+episode+'.json'),dict(checkpoint_sha256=file_sha(sample),
            archive_sha256=file_sha(temporary_archive),receipt_sha256=file_sha(temporary_receipt),release_paths=[str(sample),str(temporary_archive)]))
        for path in [sample,temporary_archive]:
            if path.is_symlink() or not path.is_file() or r not in path.resolve().parents:raise ValueError('Unowned smoke cache')
        sample.unlink();temporary_archive.unlink()
        free=shutil.disk_usage(r).free;projected=8*smoke['measurements']['checkpoint']['bytes']+2*1024**3
        if free<projected:raise ValueError('Measured checkpoint/atomic/finalarchive disk projection exceeds available storage')
        m=smoke['measurements'];warm=120191/m['warm']['queries_per_second'];full=120191/m['full']['queries_per_second']
        validation=10758*m['validation']['seconds']/32;estimate=10*warm+20*full+33*validation+33*(m['checkpoint']['save_seconds']+m['checkpoint']['load_seconds'])
        compute_budget=max(3600,1.4*estimate);backup_reserve=max(1800,8*receipt['seconds'])
        if compute_budget+backup_reserve>48*3600:raise ValueError('Measured runtime exceeds bounded48h; no training launched')
        now=time.time();admission=dict(status='actual_full_s100_smoke_and_budget_passed',spec_sha256=file_sha(a.spec),review_sha256=file_sha(a.review),
            smoke_sha256=file_sha(smoke_dir/'smoke.json'),compute_cutoff=now+compute_budget,deadline=now+compute_budget+backup_reserve,
            estimated_compute_seconds=estimate,estimated_warm_epoch_seconds=warm,estimated_full_epoch_seconds=full,estimated_validation_seconds=validation,
            measured_smoke_backup_seconds=receipt['seconds'],measured_smoke_backup_bytes=receipt['bytes'],measured_checkpoint_bytes=m['checkpoint']['bytes'],
            free_disk_before_training=free,projected_transient_and_final_archive_bytes=projected,measured_smoke_parent_peak_RSS=smoke['parent_peak_RSS_bytes'],
            actual_GPU=smoke['GPU'],micro=dict(warm=64,full=32),global_batch=dict(warm=512,full=192))
        atomic_json(directory/'admission.json',admission)
        if stop['value']:raise InterruptedError('User stop before training')
        command=[sys.executable,'-m','full_s100.train','--spec',a.spec,'--out',directory/'training','--review',a.review,'--admission',directory/'admission.json']
        if a.resume:command+=['--resume',directory/'training/latest.pth']
        run_bounded(command,directory/('training_'+episode+'.log'),directory/'events.jsonl',admission['compute_cutoff']+45,stop=lambda:stop['value'])
    except Exception as e:error=repr(e)
    finally:
        atomic_json(directory/'terminal.json',dict(error=error,finished_wall=time.time(),innovation_established=False))
        # The output tree is now stable. Every source checkpoint is retained.
        try:
            run_bounded([sys.executable,r/'tools/backup_auxiliary78.py','--root',directory,'--archive',r/(backup_name+'.tar.gz'),'--receipt',r/(backup_name+'.backup_receipt.json'),
                '--oss-cli',a.oss_cli,'--destination','oss://ARCHIVE_DISABLED/'+backup_name+'.tar.gz'],
                r/(backup_name+'.upload.log'),r/(backup_name+'.upload.events.jsonl'),time.time()+backup_reserve)
        except Exception as e:backup_error=repr(e)
        atomic_json(r/(backup_name+'.final.json'),dict(error=error,backup_error=backup_error,finished_wall=time.time(),scientific_claim_supported=False))
    if error or backup_error:raise SystemExit(1)

if __name__=='__main__':main()

