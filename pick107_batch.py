"""Choose a training microbatch from measured two-step CUDA probes."""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main():
    smaller,larger = 0,0
    size = 64
    for _ in range(9):
        log = ROOT/f'probe107_{size}.log'
        with log.open('w') as stream:
            rc = subprocess.call([sys.executable,'-u','tune107.py','--probe',str(size)],
                                 cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT)
        if rc:
            error = log.read_text()
            if 'CUDA out of memory' not in error and 'CUBLAS_STATUS_ALLOC_FAILED' not in error:
                raise RuntimeError(error)
            larger = size
            print('PROBE_OOM',size,flush=True)
        else:
            data = json.loads((ROOT/f'probe107_{size}.json').read_text())
            print('PROBE',json.dumps(data),flush=True)
            if 70<=data['percent']<=93:
                (ROOT/'batch107.json').write_text(json.dumps(data,indent=2))
                print('CHOSEN_BATCH',size,flush=True)
                return
            if data['percent']>93:
                larger = size
            else:
                smaller = size
        if larger:
            candidate = ((larger+smaller)//8)*4
        else:
            candidate = size+32
        if candidate<=smaller or candidate==size:
            break
        size = candidate
    raise RuntimeError('No batch met the measured 70–93% reserved-memory target')


if __name__ == '__main__':
    main()
