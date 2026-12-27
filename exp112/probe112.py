"""Select physical batches after real forward, backward and optimizer steps."""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path('/hy-tmp/exp112')
BASE = (
    '/hy-tmp/exp107','/hy-tmp/exp108/instance','/hy-tmp/exp108/instance.pth',
    '/hy-tmp/exp110/official_masks110.json.gz',
)


def probe(stage):
    def run_batch(n):
        run = ROOT/'batch_probes'/f'stage{stage}_b{n}'
        log = run.with_suffix('.log')
        result = run/'probe.json'
        if result.exists():
            return json.loads(result.read_bytes())
        with log.open('w') as stream:
            proc = subprocess.run(
                [sys.executable,'-u','train_joint112.py',*BASE,str(run),'--probe-stage',str(stage),
                 '--warm-batch',str(n),'--joint-batch',str(n),
                 '--initial','/hy-tmp/exp111/runs/hard_11001/epoch5.pt',
                 '--negative-file','/hy-tmp/exp111/mine25/negatives.json'],
                cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT)
        if proc.returncode:
            error = log.read_text(errors='replace')
            if 'CUDA out of memory' not in error:
                raise RuntimeError(error)
            return None
        return json.loads(result.read_bytes())

    below,above,batch = 0,0,(64 if stage==1 else 40)
    safe = []
    for _ in range(7):
        sample = run_batch(batch)
        portion = (max(sample['device_used_mib'],sample['peak_reserved_mib'])/
                   sample['total_mib']) if sample else 1.
        print('MEASURED',stage,batch,round(portion*100,2),sample,flush=True)
        if portion<=.90:
            safe.append(dict(sample,device_fraction=portion))
        if .70<=portion<=.90:
            return dict(sample,device_fraction=portion)
        if portion>.90:
            above = batch
        else:
            below = batch
        if above:
            candidate = ((above+below)//4)*2
        else:
            candidate = batch+8
        if candidate<=below or candidate==batch:
            break
        batch = candidate
    if safe:
        fallback = max(safe,key=lambda r:r['device_fraction'])
        print('BELOW_TARGET',stage,fallback['batch'],flush=True)
        return fallback
    raise RuntimeError(f'No safe measured batch in stage {stage}')


def main():
    (ROOT/'batch_probes').mkdir(exist_ok=True)
    path = ROOT/'batch_policy.json'
    if path.exists():
        return
    policy = {name:probe(stage) for name,stage in (('warm',1),('joint',3))}
    temp = path.with_suffix('.part')
    temp.write_text(json.dumps(policy,indent=2))
    temp.replace(path)
    print('BATCH_POLICY',json.dumps(policy),flush=True)


if __name__=='__main__':
    main()
