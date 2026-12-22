#!/bin/bash
set -Eeuo pipefail
cd /root/exp89
exec 9>pilot.lock
flock -n 9 || exit 11
test ! -f result/done.json || exit 0
source /root/exp87/paths87.sh
export CUDA_VISIBLE_DEVICES=0 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
echo "$$" >pid89
status(){ echo "$(date -u +%FT%TZ) $*" | tee status89; }
trap 'rc=$?; status "EXIT $rc"; kill "$mon" 2>/dev/null || true' EXIT
nvidia-smi -i 0 --query-gpu=timestamp,memory.used,utilization.gpu,power.draw --format=csv -l 30 >>gpu89.csv &
mon=$!
status 'CPU preflight then wait for B'
sha256sum -c SHA256SUMS
python -u pilot89.py after-b
test -s result/done.json && test -s result/comparison.json || exit 12

