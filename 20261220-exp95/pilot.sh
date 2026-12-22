#!/bin/bash
set -euo pipefail
cd /root/exp95
exec 9>pilot.lock
flock -n 9 || exit 2
export PATH=/usr/local/miniconda3/bin:$PATH OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=0 PYTHONDONTWRITEBYTECODE=1
trap 'echo $? >pilot.exit' EXIT
run_pilot() { python -u train.py 2>&1 | tee -a pilot.log; }
rc=0
run_pilot || rc=$?
if [[ "$rc" == 42 ]]; then run_pilot; else exit "$rc"; fi
