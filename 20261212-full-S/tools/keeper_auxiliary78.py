"""Single-invocation fixed N/M pilot, deadline, and evidence backup controller.

Requires a separately measured, reviewed admission. Does not create one, retry
training, admit full-budget experiments, or operate the GPU provider account.
"""
import argparse
import json
import math
import os
import shutil
import signal
import sys
import time
from pathlib import Path
from process_deadline78 import run_bounded
from runtime_state78 import atomic_json,file_sha
from budget_auxiliary78 import estimate_pilot
from backup_auxiliary78 import snapshot_inputs


SOURCES=('train_auxiliary78.py','auxiliary_interface78.py','runtime_state78.py',
         'target_preserving_crop78.py','stage_runtime78.py','evaluate_auxiliary78.py',
         'prepare_input_spec78.py','lock_checkpoints78.py','analyze_auxiliary78_pilot.py',
         'budget_auxiliary78.py','process_deadline78.py','backup_auxiliary78.py',
         'keeper_auxiliary78.py','preflight_auxiliary78.py')


def validate_start(spec,admission_path,review_path):
    admission=json.loads(admission_path.read_text(encoding='utf-8'))
    review=json.loads(review_path.read_text(encoding='utf-8'))
    if not all(review.get(k) is True for k in ['review_completed','full_package_review_complete',
                                              'review_positive','gpu_sanity_admission']):
        raise ValueError('Full actual package review not completed/admitted')
    if review.get('blocking'):raise ValueError('Unresolved full-package blockers')
    directory=Path(__file__).resolve().parent
    hashes={n:file_sha(directory/n) for n in SOURCES}
    if any(review.get('source_sha256',{}).get('tools/'+n)!=v for n,v in hashes.items()):
        raise ValueError('Source differs from actual full-package review')
    if admission.get('status')!='gpu_preflight_and_budget_passed' or admission.get('resource_stage')!='pilot':
        raise ValueError('Real pilot measurement admission required')
    if admission['input_spec_sha256']!=file_sha(spec) or admission['full_package_review_sha256']!=file_sha(review_path):
        raise ValueError('Input/review changed after real measurement')
    combined=dict(admission['execution_sources_sha256'],**admission['orchestration_sources_sha256'])
    if combined!=hashes:raise ValueError('Measured source package changed')
    start,cutoff,deadline=[float(admission[k]) for k in ['first_gpu_started_at','compute_cutoff','deadline']]
    if not all(math.isfinite(v) for v in [start,cutoff,deadline]) or not start<=time.time()<cutoff<deadline:
        raise ValueError('Invalid/expired real resource window')
    if deadline-start>7200 or deadline-cutoff<1200:raise ValueError('Pilot hard cap/reserve violated')
    report_path=Path(admission['preflight_report'])
    if not report_path.is_absolute():report_path=admission_path.parent/report_path
    if file_sha(report_path)!=admission['preflight_report_sha256']:raise ValueError('Actual preflight changed')
    report=json.loads(report_path.read_text(encoding='utf-8'))
    if report.get('status')!='completed_actual_gpu_preflight' or report.get('temporary_optimizer_updates')!=24:
        raise ValueError('Actual completed functional/timing report required')
    if report['full']['initial_parity']['status']!='actual_model_initial_parity_passed':
        raise ValueError('Actual native/identity-affine model parity missing')
    receipt=report_path.parent/'temporary_backup_receipt.json'
    if file_sha(receipt)!=report['checkpoint_backup_receipt_sha256']:
        raise ValueError('Actual checkpoint timing upload receipt changed')
    if json.loads(receipt.read_text(encoding='utf-8'))['status']!='archive_uploaded_success200':
        raise ValueError('Actual checkpoint upload timing not successful')
    records_receipt=Path(admission['preflight_records_backup_receipt'])
    if not records_receipt.is_absolute():records_receipt=admission_path.parent/records_receipt
    if file_sha(records_receipt)!=admission['preflight_records_backup_receipt_sha256'] or json.loads(
            records_receipt.read_text(encoding='utf-8'))['status']!='archive_uploaded_success200':
        raise ValueError('Completed preflight records not successfully backed up')
    # The900s subcap applies to preflight, not to human/review/launch latency
    # after it completed. That latency still consumes the total7200s window.
    recorded=json.loads((report_path.parent/'budget_from_actual_measurements.json').read_text(encoding='utf-8'))
    if recorded['measured_preflight_elapsed_seconds']>900:raise ValueError('Preflight exceeded its subcap')
    budget=estimate_pilot(report['measurements'],recorded['measured_preflight_elapsed_seconds'])
    if not budget['fits_fixed_hard_cap'] or deadline-cutoff<budget['backup_reserve_seconds'] or time.time()+budget['compute_upper_seconds']>cutoff:
        raise ValueError('Actual measured remaining work no longer fits; do not start formal training')
    expected=[dict(domain=780001,arm=a,stop_epoch=e) for a,e in [('N',2),('N',3),('M',3)]]
    if admission['allowed_phases']!=expected:raise ValueError('Only fixed warmup/N/M prefix may run')
    expected_eval=[dict(domain=780001,arm=a,epoch=3,split='val') for a in ['N','M']]
    if admission['allowed_evaluations']!=expected_eval:raise ValueError('Only fixed dev2048 evaluations allowed')
    return admission,hashes


def main():
    parser=argparse.ArgumentParser()
    for name in ['input-spec','execution-admission','full-package-review','out','oss-cli']:
        parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--backup-destination',required=True)
    cli=parser.parse_args()
    if os.name!='posix':raise RuntimeError('GPU keeper is POSIX-only')
    cli.out=cli.out.resolve()
    spec=cli.input_spec.resolve();admission_path=cli.execution_admission.resolve()
    review_path=cli.full_package_review.resolve()
    admission,hashes=validate_start(spec,admission_path,review_path)
    # Exclusive directory creation is also the local launch lock. No automatic
    # recovery/restart is inferred from a stale file or observation timeout.
    cli.out.mkdir(parents=True,exist_ok=False)
    stop={'requested':False}
    def request_stop(number,frame):stop['requested']=True
    signal.signal(signal.SIGTERM,request_stop);signal.signal(signal.SIGINT,request_stop)
    events=cli.out/'child_events.jsonl'
    tools=Path(__file__).resolve().parent
    def run(name,args,backup=False):
        cutoff=float(admission['deadline'] if backup else admission['compute_cutoff'])
        return run_bounded([sys.executable,str(tools/name)]+list(map(str,args)),
            cli.out/(name+'.'+str(time.time_ns())+'.log'),events,cutoff,
            stop=None if backup else lambda:stop['requested'])
    common=cli.out/'warmup_N';native=cli.out/'N';method=cli.out/'M'
    base=['--input-spec',spec,'--execution-admission',admission_path,'--domain','780001']
    outcome='failed_before_pilot_completion';error=None
    try:
        sources=cli.out/'sources';sources.mkdir()
        for name in SOURCES:shutil.copy2(Path(__file__).parent/name,sources/name)
        for source,name in [(spec,'input_spec.snapshot.json'),(admission_path,'admission.snapshot.json'),
                            (review_path,'full_package_review.snapshot.json')]:
            shutil.copy2(source,cli.out/name)
        snapshot_inputs(spec,cli.out)
        report_path=Path(admission['preflight_report'])
        if not report_path.is_absolute():report_path=admission_path.parent/report_path
        preflight=cli.out/'preflight_evidence';preflight.mkdir()
        for name in ['actual_measurements.json','actual_environment.json','temporary_inputs.jsonl',
                     'temporary_work.jsonl','temporary_backup_receipt.json','budget_from_actual_measurements.json',
                     'worker_events.jsonl','worker.log','preflight_status.json']:
            shutil.copy2(report_path.parent/name,preflight/name)
        records_receipt=Path(admission['preflight_records_backup_receipt'])
        if not records_receipt.is_absolute():records_receipt=admission_path.parent/records_receipt
        shutil.copy2(records_receipt,preflight/'records_backup_receipt.json')
        atomic_json(cli.out/'keeper_contract.json',dict(sources=hashes,input_spec_sha256=file_sha(spec),
            admission_sha256=file_sha(admission_path),review_sha256=file_sha(review_path),
            started_wall=time.time(),scope='Fixed pilot only; no automatic full-budget admission'))
        run('train_auxiliary78.py',base+['--arm','N','--stop-epoch','2','--out',common])
        branch=common/'shared_epoch2.pth'
        run('train_auxiliary78.py',base+['--arm','N','--stop-epoch','3','--out',native,'--branch',branch])
        run('train_auxiliary78.py',base+['--arm','M','--stop-epoch','3','--out',method,'--branch',branch,
                                       '--reference-inputs',native/'train_trace.jsonl'])
        mapping=cli.out/'phase_map.json';locks=cli.out/'checkpoint_locks.json'
        atomic_json(mapping,dict(checkpoints=[dict(domain=780001,arm=a,checkpoint=a+'/latest.pth') for a in ['N','M']]))
        run('lock_checkpoints78.py',['--phase-map',mapping,'--out',locks,'--phase','pilot'])
        for arm in ['N','M']:
            run('evaluate_auxiliary78.py',base+['--arm',arm,'--epoch','3','--split','val',
                '--checkpoint-locks',locks,'--checkpoint',cli.out/arm/'fixed_epoch3.pth',
                '--out',cli.out/('evaluation_'+arm)])
        data=json.loads(spec.read_text(encoding='utf-8'))
        def asset(name):
            path=Path(data['files'][name]['path'])
            return path if path.is_absolute() else spec.parent/path
        run('analyze_auxiliary78_pilot.py',['--native',cli.out/'evaluation_N','--method',cli.out/'evaluation_M',
            '--locks',locks,'--out',cli.out/'pilot_decision.json','--val-annotations',asset('val_annotations'),
            '--canonical-pins',asset('canonical_pins')])
        outcome='pilot_evaluated_pending_independent_integrity_and_claim_review'
    except Exception as caught:
        error=repr(caught)
    finally:
        # Written before archival: archive itself records scientific terminal
        # state and cannot imply that its own future upload has succeeded.
        atomic_json(cli.out/'keeper_status.json',dict(status=outcome,error=error,
            scientific_claim_supported=False,backup_status='pending',finished_compute_wall=time.time()))
        archive=cli.out.with_name(cli.out.name+'.tar.gz')
        receipt=cli.out.with_name(cli.out.name+'.backup_receipt.json')
        backup_error=None
        try:
            run('backup_auxiliary78.py',['--root',cli.out,'--archive',archive,'--oss-cli',cli.oss_cli.resolve(),
                '--destination',cli.backup_destination,'--receipt',receipt],backup=True)
        except Exception as caught:
            backup_error=repr(caught)
        # External final record avoids changing the already uploaded archive.
        atomic_json(cli.out.with_name(cli.out.name+'.final.json'),dict(status=outcome,error=error,
            backup_status='verified_upload200' if backup_error is None else 'failed_keep_local_records',
            backup_error=backup_error,receipt_sha256=file_sha(receipt) if receipt.exists() else None,
            full_budget_admission=False,scientific_claim_supported=False,finished_wall=time.time()))
    if error or backup_error:raise SystemExit(1)


if __name__=='__main__':main()
