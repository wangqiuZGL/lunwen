#!/bin/bash
set -eu
cd /root/exp94
export PATH=/usr/local/miniconda3/bin:$PATH OMP_NUM_THREADS=3 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1

trap 'echo $? >queue.exit' EXIT
until test -e view0.exit; do sleep 2;done
test "$(cat view0.exit)" = 0
date -Is
python -u measure94.py 0 views >viewstats0.log 2>&1 &
pid=$!
python -u views94.py 1 >view1.log 2>&1
wait "$pid"
python -u confirm94.py >confirm.log 2>&1
date -Is
for p in 1 2; do python -u measure94.py "$p" views >viewstats$p.log 2>&1; done
date -Is
