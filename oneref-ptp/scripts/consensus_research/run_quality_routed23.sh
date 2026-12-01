#!/bin/bash
set -e
cd /hy-tmp/layerwise-20261127
mkdir quality_routed23.lock
trap 'echo failed > quality_routed23.status' ERR
PY=/usr/local/miniconda3/bin/python
$PY -c "import json; assert json.load(open('quality_smoke23/results.json'))['status']=='completed'"
echo training > quality_routed23.status
$PY -u train_quality_routed_ablation.py --output quality_routed23 --steps 1024 --seeds 42 43 --seconds 3600 > quality_routed23.log 2>&1
QUALIFIED=$($PY decide_quality_routed.py)
if [ -n "$QUALIFIED" ]; then
  echo full_val > quality_routed23.status
  $PY -u confirm_quality_full.py --experiment quality_routed23 --output quality_full24 --full --arms native $QUALIFIED --seconds 1800 > quality_full24.log 2>&1
fi
echo backing_up > quality_routed23.status
$PY - <<'PY2'
from pathlib import Path
import tarfile
r=Path('/hy-tmp/layerwise-20261127')
paths=['quality_routed23','quality_routed23.log','quality_smoke23/results.json','quality_smoke23/protocol.json','quality_routed_restore.json','train_quality_routed_ablation.py','quality_routed_kd.py','decide_quality_routed.py','confirm_quality_full.py','run_quality_routed23.sh']
if (r/'quality_full24/results.json').exists(): paths+=['quality_full24','quality_full24.log']
with tarfile.open(r/'quality_routed23_records.tar.gz','w:gz') as z:
    for name in paths:z.add(r/name,arcname=name)
PY2
oss cp quality_routed23_records.tar.gz oss://datasets/experiments/layerwise_20261127/quality_routed23_records.tar.gz > quality_routed23_backup.log 2>&1
echo completed_backed_up > quality_routed23.status
