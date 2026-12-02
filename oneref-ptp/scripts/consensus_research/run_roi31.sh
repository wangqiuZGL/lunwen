#!/bin/bash
set -e
cd /hy-tmp/layerwise-20261127
mkdir roi31.lock
trap 'echo failed > roi31.status' ERR
PY=/usr/local/miniconda3/bin/python
echo restoring > roi31.status
for attempt in $(seq 1 300); do
  if grep -q 'Download successfully' restore_bootstrap31.log && grep -q 'Download successfully' restore_native31.log && grep -q 'Download successfully' restore_images31.log && grep -q 'Download successfully' restore_splits31.log; then break; fi
  sleep 3
done
grep -q 'Download successfully' restore_bootstrap31.log
grep -q 'Download successfully' restore_native31.log
grep -q 'Download successfully' restore_images31.log
grep -q 'Download successfully' restore_splits31.log
$PY prepare_utility28.py > roi31_prepare.log 2>&1
$PY -c "import json; from pathlib import Path; r=Path('.'); m=json.loads((r/'utility28_manifest.json').read_text()); (r/'roi_smoke31_manifest.json').write_text(json.dumps(m[:32]))"
echo smoke > roi31.status
$PY -u collect_roi31.py --output roi_smoke31 --train-manifest /hy-tmp/layerwise-20261127/roi_smoke31_manifest.json --checkpoint-state /hy-tmp/layerwise-20261127/long_native21_seed42/final_model.pt --verify --seconds 300 > roi_smoke31.log 2>&1
$PY check_roi31_cache.py roi_smoke31 roi31_smoke_reference.pt > roi_smoke31_check.log 2>&1
echo collecting_train > roi31.status
$PY -u collect_roi31.py --output roi_train31 --train-manifest /hy-tmp/layerwise-20261127/utility28_manifest.json --checkpoint-state /hy-tmp/layerwise-20261127/long_native21_seed42/final_model.pt --verify --seconds 1200 > roi_train31.log 2>&1
$PY check_roi31_cache.py roi_train31 roi31_train_reference.pt > roi_train31_check.log 2>&1
echo collecting_val > roi31.status
$PY -u collect_roi31.py --output roi_val31 --full --checkpoint-state /hy-tmp/layerwise-20261127/long_native21_seed42/final_model.pt --verify --seconds 1200 > roi_val31.log 2>&1
$PY check_roi31_cache.py roi_val31 roi31_val_reference.pt > roi_val31_check.log 2>&1
echo backing_up > roi31.status
tar -czf roi31_records.tar.gz roi_smoke31 roi_train31 roi_val31 roi_smoke31.log roi_train31.log roi_val31.log utility28_preparation.json collect_roi31.py roi_evidence31.py cross_view_eval_rules.py frozen_refinement31.py check_roi31_cache.py run_roi31.sh
oss cp roi31_records.tar.gz oss://datasets/experiments/layerwise_20261127/roi31_records.tar.gz > roi31_backup.log 2>&1
echo completed_backed_up > roi31.status
