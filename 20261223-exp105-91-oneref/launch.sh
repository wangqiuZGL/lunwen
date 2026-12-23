#!/usr/bin/env bash
set -euo pipefail
cd /root/exp105
export PATH=/usr/local/miniconda3/bin:$PATH TZ=Asia/Shanghai CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=2 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH=/root/exp105/deps:/root/exp103/deps
exec 9>launcher.lock
flock -n 9
stamp=$(date +%Y%m%d_%H%M%S)
if test -e train.exit; then mv train.exit "train.exit.$stamp"; fi
trap 'echo $? > train.exit' EXIT
exec > >(tee -a train.log) 2>&1
date
sha256sum -c launch.sha256
test "$(cat deps.exit)" = 0
for i in {1..240}; do
  if test -s images.exit; then test "$(cat images.exit)" = 0; fi
  if test -s audit.exit; then break; fi
  sleep 5
done
test "$(cat audit.exit)" = 0
if test $(( $(date +%s) - $(stat -c %Y verified/indices.json) )) -ge 1350; then
  python -u audit105.py > "audit.$stamp.log"
fi
test "$(nvidia-smi -i 0 --query-gpu=memory.used --format=csv,noheader,nounits)" -lt 500
test ! -e full105_S/val.json
date
python -u run105.py baseline
python -u run105.py check
date
python -u run105.py train
date
