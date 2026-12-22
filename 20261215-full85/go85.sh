#!/bin/bash
set -eu
cd /hy-tmp/exp85
export OMP_NUM_THREADS=2
while kill -0 2361 2>/dev/null || kill -0 2380 2>/dev/null; do sleep 2; done
test -s images.ok && test -s val.pt && test -s testA.pt && test -s testB.pt || exit 1
date -u
python -u fast85.py train 256 >train_cache.log 2>&1
date -u
python -u fit85.py >fit.log 2>&1
date -u
python -u report85.py >metrics.log 2>&1
mkdir -p /root/full85_20261215
tar czf /root/full85_20261215/experiment85.tar.gz *.py *.sh results *.json val.pt testA.pt testB.pt val.log fit.log train_cache.log metrics.log verify.log
sha256sum /root/full85_20261215/experiment85.tar.gz
date -u
