#!/bin/bash
set -euo pipefail
cd /root/exp93
export PATH=/usr/local/miniconda3/bin:$PATH OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
common=(--assets /root/exp92/assets --indices /root/exp92 --base /root/exp93/base --spm /root/exp91/assets/beit3.spm)
device=(--images /root/exp91/images --micro 16 --precision bf16 --workers 4)
exec 9>pilot.lock
flock -n 9 || exit 2
trap 'echo $? >pilot.exit' EXIT
until [ -f scan.exit ]; do sleep 2; done
test "$(cat scan.exit)" = 0
python - <<'PY'
import json
s=json.load(open('scan93/scan.json'))['summary']
print(s)
if not s['passed']:raise SystemExit(3)
PY
for t in $(seq 1 120);do
  [ -e base/ready ] && break
  sleep 2
done
test -e base/ready
for arm in B F E;do
  date -Is; echo "start $arm"
  out=pilot-$arm
  if [ -f "$out/val2.json" ]; then continue; fi
  flags=()
  if [ -f "$out/latest.pt" ]; then flags=(--resume);fi
  python -u app93/run93.py fit "${common[@]}" "${device[@]}" --scan scan93/scan.json --stage pilot --arm "$arm" --until 2 --out "$out" "${flags[@]}"
  test -f "$out/val2.json"
  date -Is; echo "done $arm"
done
for right in B E;do
  python -u app93/run93.py compare "${common[@]}" --left pilot-F/val2.pt --right "pilot-$right/val2.pt" --out "F_vs_$right.json"
done
date -Is
