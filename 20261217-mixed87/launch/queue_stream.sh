#!/bin/bash
set -Eeuo pipefail
cd /root/exp87
exec 9>queue.lock
flock -n 9 || exit 10
source paths87.sh
export CUDA_VISIBLE_DEVICES=0 MKL_NUM_THREADS=1
export PYTHONUNBUFFERED=1
phase=setup
status(){ echo "$(date -u +%FT%TZ) $*" | tee /root/exp87/state; }
trap 'rc=$?; status "EXIT $rc $phase"; kill "$mon" 2>/dev/null || true' EXIT
nvidia-smi --query-gpu=timestamp,memory.used,utilization.gpu,power.draw --format=csv -l 30 >>gpu.csv &
mon=$!
for plan in pilotBox87 pilotMask87; do
 declare -n args="$plan"
 out="${args[-3]}"
 cd "$EXP87/mixed87"
 for step in probe backbone heads val; do
  phase="$plan/$step"
  case $step in
   probe) donefile=probe.json;;
   backbone) donefile=lock.json;;
   heads) donefile=heads_lock.json;;
   val) donefile=val.json;;
  esac
  if test -s "$out/$donefile"; then continue; fi
  status "$phase" 
  test "$(df -Pk /root | awk 'END{print $4}')" -gt 9500000
  entry=run87.py
  if [[ "$step" == heads || "$step" == val ]]; then entry=../stream87.py; fi
  python -u "$entry" "$step" "${args[@]}" --execute
  test -s "$out/$donefile"
 done
done
phase=paired
python paired87.py inputs/instances_nogoogle.json "${pilotMask87[-3]}" --reference "${pilotBox87[-3]}" > "$EXP87/paired.json"
phase=complete

