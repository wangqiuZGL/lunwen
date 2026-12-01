#!/bin/bash
set -e
cd /hy-tmp/layerwise-20261127
mkdir patch_aligned26.lock
trap 'echo failed > patch_aligned26.status' ERR
PY=/usr/local/miniconda3/bin/python
$PY -c "import json; assert json.load(open('patch_smoke26/results.json'))['status']=='completed'"
echo training > patch_aligned26.status
$PY -u train_patch_aligned.py --output patch_aligned26 --steps 1024 --seeds 42 43 --seconds 3600 > patch_aligned26.log 2>&1
QUALIFIED=$($PY decide_patch_aligned.py)
if [ -n "$QUALIFIED" ]; then
  echo full_val > patch_aligned26.status
  $PY -u confirm_patch_full.py --experiment patch_aligned26 --output patch_full27 --full --arms native $QUALIFIED --seconds 1800 > patch_full27.log 2>&1
fi
echo backing_up > patch_aligned26.status
$PY - <<'PY2'
from pathlib import Path
import tarfile
r=Path('/hy-tmp/layerwise-20261127')
paths=['patch_aligned26','patch_aligned26.log','patch_smoke26/results.json','patch_smoke26/protocol.json','quality_routed_restore.json','train_patch_aligned.py','patch_geometry_supervision.py','decide_patch_aligned.py','confirm_patch_full.py','run_patch_aligned26.sh']
if (r/'patch_full27/results.json').exists(): paths+=['patch_full27','patch_full27.log']
with tarfile.open(r/'patch_aligned26_records.tar.gz','w:gz') as z:
    for name in paths:z.add(r/name,arcname=name)
PY2
oss cp patch_aligned26_records.tar.gz oss://datasets/experiments/layerwise_20261127/patch_aligned26_records.tar.gz > patch_aligned26_backup.log 2>&1
echo completed_backed_up > patch_aligned26.status
