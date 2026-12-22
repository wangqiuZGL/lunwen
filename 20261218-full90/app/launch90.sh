#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=0
exec 9>../queue.lock
flock -n 9 || exit 4
trap 'echo $? > ../queue.exit' EXIT
sha256sum -c ../manifest
python -m unittest -v test87 test90
while [[ ! -f ../check.exit ]]; do sleep 3; done
test "$(cat ../check.exit)" = 0
python -u start90.py train --arm S --execute --checked ../verified

