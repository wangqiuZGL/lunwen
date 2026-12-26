#!/usr/bin/env bash
set -euo pipefail
cd /hy-tmp/pilot106
export PATH=/usr/local/miniconda3/bin:$PATH
export PYTHONPATH="$PWD/deps" OMP_NUM_THREADS=2 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=0 TZ=Asia/Shanghai
for step in env assets data; do
  until test -s "$step.exit"; do sleep 4; done
  test "$(cat "$step.exit")" = 0
done
test "$(nvidia-smi -i 0 --query-gpu=memory.used --format=csv,noheader,nounits)" -lt 500
python -u prepare_native_eval.py
python -u pilot106.py --smoke
python -u pilot106.py
