#!/usr/bin/env bash
set -uo pipefail
cd /hy-tmp/exp111
exec 9>queue.lock
flock -w 90 9 || exit 2
export PATH=/usr/local/miniconda3/bin:$PATH
export CUDA_VISIBLE_DEVICES=0 TZ=Asia/Shanghai OMP_NUM_THREADS=2 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 WANDB_MODE=disabled
export PYTHONPATH=/hy-tmp/exp108/iv_lmdb:/hy-tmp/exp108/iv_compat:/hy-tmp/exp108/iv_extra:/hy-tmp/exp108/iv_deps:/hy-tmp/exp108/iv_det:/hy-tmp/exp108/iv_d2:/hy-tmp/exp107/deps
export LD_LIBRARY_PATH=/usr/local/cuda-11.8/lib64:${LD_LIBRARY_PATH:-}
base=(/hy-tmp/exp107 /hy-tmp/exp108/instance /hy-tmp/exp108/instance.pth /hy-tmp/exp110/official_masks110.json.gz)
hard=(--negative-file /hy-tmp/exp111/mine25/negatives.json --rank-weight .25)

log() { printf '%s %s\n' "$(date -Iseconds)" "$*"; }
idle() {
  until test "$(nvidia-smi -i 0 --query-gpu=memory.used --format=csv,noheader,nounits)" -lt 500; do sleep 5; done
}
run() {
  local id=$1 rc
  shift
  if test -f "logs/$id.exit"; then return "$(cat "logs/$id.exit")"; fi
  if test -e "runs/$id"; then log "BLOCKED $id existing partial output"; return 1; fi
  idle
  log "START $id $*"
  python -u train_campaign.py "${base[@]}" "/hy-tmp/exp111/runs/$id" "$@" 9>&- > "logs/$id.log" 2>&1
  rc=$?
  printf '%s\n' "$rc" > "logs/$id.exit.part"
  mv "logs/$id.exit.part" "logs/$id.exit"
  log "DONE $id exit=$rc"
  return "$rc"
}

idle
python -u probe_batches111.py 9>&- > batch_probe.log 2>&1 || { log "BATCH_PROBE_FAILED"; exit 1; }
read -r warm joint < <(python -c 'import json; p=json.load(open("batch_policy.json")); print(p["warm"]["batch"],p["joint"]["batch"])')
[[ $warm =~ ^[0-9]+$ && $joint =~ ^[0-9]+$ ]] || exit 1
fast=(--warm-batch "$warm" --joint-batch "$joint")
log "BATCH_PROBED $warm $joint"

run base_11002 --seed 11002 "${fast[@]}"
run noalign_11002 --seed 11002 --no-align "${fast[@]}"
run base_11003 --seed 11003 "${fast[@]}"
if rival="$(python choose_fast111.py challenger)"; then
  log "CHALLENGER $rival"
  if test "$rival" = hard; then
    run hard_11002 --seed 11002 "${fast[@]}" "${hard[@]}"
    run hard_11003 --seed 11003 "${fast[@]}" "${hard[@]}"
  else
    run noalign_11003 --seed 11003 --no-align "${fast[@]}"
    run base_11004 --seed 11004 "${fast[@]}"
    run noalign_11004 --seed 11004 --no-align "${fast[@]}"
  fi
  if winner="$(python choose_fast111.py expansion)"; then
    log "EXPANSION $winner"
    if test "$(cat assets50.exit)" = 0; then
      data=(--records-root /hy-tmp/exp111/data50 --seed 11002)
      case "$winner" in
        hard)
          if run mine50 "${data[@]}" --mine /hy-tmp/exp110/formal/epoch6.pt --categories /hy-tmp/exp111/data50/categories50.json; then
            run expand50 "${data[@]}" "${fast[@]}" --epoch-records 28387 --rank-weight .25 --negative-file /hy-tmp/exp111/runs/mine50/negatives.json
          fi
          ;;
        noalign) run expand50 "${data[@]}" "${fast[@]}" --epoch-records 28387 --no-align ;;
        base) run expand50 "${data[@]}" "${fast[@]}" --epoch-records 28387 ;;
      esac
    else
      log "BLOCKED 50% dataset restoration"
    fi
  fi
fi
python choose111.py summary
test -s runs/expand50/official_acc50.json || { log "CAMPAIGN_INCOMPLETE"; exit 1; }
log "CAMPAIGN_COMPLETE"
