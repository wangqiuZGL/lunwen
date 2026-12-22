#!/usr/bin/env bash
set -euo pipefail
cd /root/exp104
export PATH=/usr/local/miniconda3/bin:$PATH
export PYTHONPATH=/root/exp103/deps CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
exec 9>launcher.lock
flock -n 9
mode=${1:?probe or train}
case "$mode" in probe|train) ;; *) exit 64;; esac
stamp=$(date -u +%Y%m%d_%H%M%S)
if test -e "$mode.exit"; then mv "$mode.exit" "$mode.exit.$stamp"; fi
trap 'echo $? > "$mode.exit"' EXIT
exec > >(tee -a "$mode.log") 2>&1
date -u
test "$(cat data.exit)" = 0
test "$(cat mask.exit)" = 0
if test "$mode" = train; then
  test "$(cat probe.exit)" = 0
  for ((i=0; i<240; i++)); do
    if [[ $(find images -name '*.jpg' | wc -l) == 26973 ]]; then break; fi
    if (( i % 8 == 0 )); then echo "waiting $(date -u) $(find images -name '*.jpg'|wc -l) images"; fi
    sleep 15
  done
  test "$(find images -name '*.jpg'|wc -l)" = 26973
  python -u restore104.py --verify --workers 10 > "verify.$stamp.log"
  python -c "import json,hashlib,pathlib; p=pathlib.Path; p('pixels.json').write_text(json.dumps(dict(count=26973,registry=hashlib.sha256(p('images.json').read_bytes()).hexdigest())))"
fi
test "$(nvidia-smi -i 0 --query-gpu=memory.used --format=csv,noheader,nounits)" -lt 500
python -u run104.py "$mode"
date -u
