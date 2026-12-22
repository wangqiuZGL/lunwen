"""Outcome-blind fixed pilot estimate; this pure function cannot admit a job."""
import math


MEASUREMENTS = ('frozen_32_micro_seconds','full_32_micro_seconds','eval_32_queries_seconds',
                'max_build_seconds','checkpoint_write_seconds','checkpoint_load_seconds',
                'checkpoint_hash_seconds','compression_upload_seconds')


def estimate_pilot(measurements, elapsed_preflight_seconds):
    if set(measurements) != set(MEASUREMENTS):
        raise ValueError('All real timing observations required; no default/fallback timings')
    if any(isinstance(v,bool) or not isinstance(v,(int,float)) or
           not math.isfinite(v) or v<=0 for v in measurements.values()):
        raise ValueError('Missing/nonpositive/nonfinite timing observation')
    elapsed=float(elapsed_preflight_seconds)
    if not math.isfinite(elapsed) or elapsed < 0:raise ValueError('Invalid measured preflight elapsed time')
    warm_micro=math.ceil(24125/8)
    full_micro=math.ceil(24125/16)
    updates_per_epoch=math.ceil(24125/32)
    physical_updates=4*updates_per_epoch
    # Common warmup2, N full1, M full1. All within-stage periodic writes,
    # start/end writes, and the extra shared_epoch2 snapshot are included.
    periodic=(updates_per_epoch-1)//128
    checkpoint_writes=4*(1+periodic+1)+1
    m=measurements
    train=2*warm_micro*m['frozen_32_micro_seconds']/32+2*full_micro*m['full_32_micro_seconds']/32
    evaluate=2*2048*m['eval_32_queries_seconds']/32
    setup=5*(2*m['max_build_seconds']+m['checkpoint_load_seconds'])
    checkpoint=checkpoint_writes*m['checkpoint_write_seconds']
    # Three phase status hashes, four source/frozen panel hashes, two own eval hashes.
    hashes=9*m['checkpoint_hash_seconds']
    snapshot_copy=2*m['checkpoint_write_seconds']  # conservative if hardlinks unavailable
    compute_upper=1.5*(train+evaluate+setup+checkpoint+hashes+snapshot_copy)
    # Full backup includes two shared snapshots and N/M state. Three times the
    # full-state sample plus a20min floor covers its larger raw payload.
    backup=max(1200.,3*m['compression_upload_seconds'])
    total=elapsed+compute_upper+backup
    return dict(physical_retained_updates=physical_updates,logical_retained_updates=6*updates_per_epoch,
        temporary_preflight_updates=24,warmup_microbatches=2*warm_micro,full_microbatches=2*full_micro,
        expected_checkpoint_writes=checkpoint_writes,training_estimate_seconds=train,
        evaluation_estimate_seconds=evaluate,setup_estimate_seconds=setup,
        checkpoint_estimate_seconds=checkpoint,hash_estimate_seconds=hashes,
        snapshot_copy_estimate_seconds=snapshot_copy,compute_upper_seconds=compute_upper,
        backup_reserve_seconds=backup,measured_preflight_elapsed_seconds=elapsed,
        total_upper_seconds=total,hard_cap_seconds=7200,
        fits_fixed_hard_cap=bool(elapsed<=900 and total<=7200),
        scope='Arithmetic estimate only. Requires actual GPU/function/source checks and measured timings; '
              'never substitutes for them and never grants training admission itself.')
