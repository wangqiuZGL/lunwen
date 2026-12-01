#!/bin/bash
set -e
cd /hy-tmp/layerwise-20261127
mkdir utility28.lock
trap 'echo failed > utility28.status' ERR
PY=/usr/local/miniconda3/bin/python
echo preparing > utility28.status
for attempt in $(seq 1 150); do
  if $PY -c "import zipfile;assert zipfile.is_zipfile('images.zip')" 2>/dev/null; then break; fi
  sleep 2
done
$PY -c "import zipfile;assert zipfile.is_zipfile('images.zip')"
test -f utility28_preparation.json
echo collecting > utility28.status
$PY -u collect_utility28.py --output utility_train28 --train-manifest /hy-tmp/layerwise-20261127/utility28_manifest.json --checkpoint-state /hy-tmp/layerwise-20261127/long_native21_seed42/final_model.pt --verify --seconds 1500 > utility_train28.log 2>&1
echo backing_up > utility28.status
tar -czf utility28_records.tar.gz utility_train28 utility_train28.log utility28_manifest.json utility28_preparation.json collect_utility28.py prepare_utility28.py run_utility28.sh
oss cp utility28_records.tar.gz oss://datasets/experiments/layerwise_20261127/utility28_records.tar.gz > utility28_backup.log 2>&1
echo completed_backed_up > utility28.status
