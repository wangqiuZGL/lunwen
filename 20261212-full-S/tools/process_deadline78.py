"""Bounded POSIX child-process lifecycle; never reconnects/restarts a workload."""
import os
import signal
import subprocess
import time
from pathlib import Path
from runtime_state78 import append_jsonl


def signal_group(process, number):
    # Only the session created by this invocation is targeted, never name/pattern matches.
    if process.poll() is not None:
        return
    try:
        os.killpg(process.pid, number)
    except ProcessLookupError:
        pass


def run_bounded(command, log_path, events_path, cutoff_wall, grace_seconds=45., stop=None):
    if os.name != 'posix':
        raise RuntimeError('Actual deployment requires POSIX process-group semantics')
    if stop is not None and stop():raise InterruptedError('Parent stopped before child launch')
    remaining=float(cutoff_wall)-time.time()
    if remaining <= grace_seconds or grace_seconds <= 0:
        raise TimeoutError('Insufficient time for a child plus graceful shutdown')
    mono_limit=time.monotonic()+remaining
    started=time.time()
    log_path=Path(log_path)
    with log_path.open('xb') as output:
        process=subprocess.Popen(list(map(str,command)),stdout=output,stderr=subprocess.STDOUT,
                                 start_new_session=True,stdin=subprocess.DEVNULL)
        reason=None
        try:
            append_jsonl(events_path,dict(event='child_started',pid=process.pid,command=list(map(str,command)),
                                         wall=started,cutoff_wall=cutoff_wall))
            while process.poll() is None:
                left=min(cutoff_wall-time.time(),mono_limit-time.monotonic())
                if reason is None and (left<=grace_seconds or stop is not None and stop()):
                    reason='parent_stop' if stop is not None and stop() else 'deadline'
                    signal_group(process,signal.SIGTERM)
                    # User/parent stop gets at most the same45s grace, not the whole budget.
                    mono_limit=min(mono_limit,time.monotonic()+grace_seconds)
                    append_jsonl(events_path,dict(event='child_term_sent',pid=process.pid,reason=reason,wall=time.time()))
                if min(cutoff_wall-time.time(),mono_limit-time.monotonic())<=0:
                    signal_group(process,signal.SIGKILL)
                    reason=reason or 'deadline_hard_kill'
                    break
                time.sleep(.2)
            code=process.wait(timeout=10)
        except BaseException:
            signal_group(process,signal.SIGKILL)
            process.wait(timeout=10)
            raise
        finally:
            # A driver may exit while its own DataLoader descendants remain. The
            # session is ours; terminate residual members even after leader exit.
            try:os.killpg(process.pid,signal.SIGKILL)
            except ProcessLookupError:pass
    result=dict(pid=process.pid,exit_code=code,stop_reason=reason,wall_started=started,
                wall_finished=time.time(),seconds=time.time()-started)
    append_jsonl(events_path,dict(event='child_terminal',**result))
    if reason is not None:raise TimeoutError('Child stopped: '+str(result))
    if code != 0:raise RuntimeError('Child failed: '+str(result))
    return result
