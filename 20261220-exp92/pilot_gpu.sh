#!/bin/bash
set -eu
cd /root/exp92/app92
export PATH=/usr/local/miniconda3/bin:$PATH OMP_NUM_THREADS=3 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
trap 'echo $? > /root/exp92/pilot.exit' EXIT
for p in probe propose; do
 date -Is; echo "$p"
 python -u run92.py "$p" --assets /root/exp92/assets --old /root/exp92/prior --images /root/exp91/images --spm /root/exp91/assets/beit3.spm --out /hy-tmp/exp92_pilot --micro 32 --workers 4 --execute
done
if python -c "import json,sys;sys.exit(0 if json.load(open('/hy-tmp/exp92_pilot/history.json'))[-1]['coverage_ok'] else 1)"; then
 date -Is; echo selector
 python -u run92.py select --assets /root/exp92/assets --old /root/exp92/prior --images /root/exp91/images --spm /root/exp91/assets/beit3.spm --out /hy-tmp/exp92_pilot --micro 32 --workers 4 --execute
else
 echo 'COVERAGE STOP'
fi
date -Is
