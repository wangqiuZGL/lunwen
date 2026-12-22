#!/bin/bash
set -euo pipefail
cd /root/exp96
export PATH=/usr/local/miniconda3/bin:$PATH OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
exec 9>pilot96.lock
flock -n 9 || exit 2
if [ -f pilot96.exit ] && grep -qx 0 pilot96.exit; then echo "run already complete"; exit 0; fi
trap 'echo $? >pilot96.exit' EXIT
echo running >pilot96.exit
CUDA_VISIBLE_DEVICES=0 python -u run96.py train 2>&1 | tee -a pilot96.log
CUDA_VISIBLE_DEVICES='' python -u compare96.py 2>&1 | tee -a pilot96.log
sha256sum P/model10.pt P/train*.json P/val*.pt P/val*.json comparison96.json code96.json pilot96.log > final96.sha256
sha256sum -c final96.sha256
tar -czf exp96-final.tar.gz.tmp P/model10.pt P/train*.json P/val*.pt P/val*.json comparison96.json code96.json final96.sha256 pilot96.log *.py *.sh protocol96.json cpu_pass.json image_pass.json
tar -tzf exp96-final.tar.gz.tmp >/dev/null
mv -f exp96-final.tar.gz.tmp exp96-final.tar.gz
sha256sum exp96-final.tar.gz > exp96-final.tar.gz.sha256
sha256sum -c exp96-final.tar.gz.sha256
