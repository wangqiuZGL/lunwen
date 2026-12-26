#!/usr/bin/env bash
set -euo pipefail
cd /hy-tmp/exp107
export PATH=/usr/local/miniconda3/bin:$PATH
export PYTHONPATH="$PWD/deps" OMP_NUM_THREADS=2 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=0 TZ=Asia/Shanghai
until test -s train.exit; do sleep 3; done
test "$(cat train.exit)" = 0
test "$(nvidia-smi -i 0 --query-gpu=memory.used --format=csv,noheader,nounits)" -lt 500
python -u pick107_batch.py
test -s teacher107.pt || python -u tune107.py --teacher
python -u tune107.py --batch "$(python -c 'import json; print(json.load(open("batch107.json"))["batch"])')"
until test -s official_data.exit; do sleep 3; done
test "$(cat official_data.exit)" = 0
python -u official107.py
