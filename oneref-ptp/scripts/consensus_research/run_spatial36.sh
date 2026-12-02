#!/bin/bash
set -euo pipefail
cd /hy-tmp/layerwise-20261127
mkdir spatial36.lock
trap 'echo failed > spatial36.status' ERR
PY=/usr/local/miniconda3/bin/python
echo smoke > spatial36.status
$PY -u collect_spatial36.py --output spatial_smoke36 --manifest "$PWD/spatial36_manifest32.json" --reference "$PWD/spatial36_reference/predictions.pt" --seconds 300 > spatial_smoke36.log 2>&1
echo pilot512 > spatial36.status
$PY -u collect_spatial36.py --output spatial_pilot36 --manifest "$PWD/spatial36_manifest512.json" --reference "$PWD/spatial36_reference/predictions.pt" --seconds 600 > spatial_pilot36.log 2>&1
echo backing_up > spatial36.status
tar -czf spatial36_records.tar.gz spatial_smoke36 spatial_pilot36 spatial_smoke36.log spatial_pilot36.log collect_spatial36.py spatial_candidates36.py run_spatial36.sh spatial36_manifest32.json spatial36_manifest512.json
oss cp spatial36_records.tar.gz oss://datasets/experiments/layerwise_20261127/spatial36_records.tar.gz > spatial36_backup.log 2>&1
echo completed_backed_up > spatial36.status
