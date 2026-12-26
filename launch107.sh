#!/usr/bin/env bash
set -euo pipefail
cd /hy-tmp/exp107
export PATH=/usr/local/miniconda3/bin:$PATH
export PYTHONPATH="$PWD/deps" OMP_NUM_THREADS=2 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=0 TZ=Asia/Shanghai
until test -s data.exit; do sleep 3; done
test "$(cat data.exit)" = 0
test "$(nvidia-smi -i 0 --query-gpu=memory.used --format=csv,noheader,nounits)" -lt 500
python -u train107.py --check
python -u train107.py --smoke
python -u train107.py
