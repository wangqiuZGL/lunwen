#!/usr/bin/env bash
set -uo pipefail
cd /hy-tmp/exp111
exec 9>queue.lock
flock -w 90 9 || exit 2
export PATH=/usr/local/miniconda3/bin:$PATH
export CUDA_VISIBLE_DEVICES=0 TZ=Asia/Shanghai OMP_NUM_THREADS=2 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 WANDB_MODE=disabled
export PYTHONPATH=/hy-tmp/exp108/iv_lmdb:/hy-tmp/exp108/iv_compat:/hy-tmp/exp108/iv_extra:/hy-tmp/exp108/iv_deps:/hy-tmp/exp108/iv_det:/hy-tmp/exp108/iv_d2:/hy-tmp/exp107/deps
export LD_LIBRARY_PATH=/usr/local/cuda-11.8/lib64:${LD_LIBRARY_PATH:-}
mkdir -p runs logs
base=(/hy-tmp/exp107 /hy-tmp/exp108/instance /hy-tmp/exp108/instance.pth /hy-tmp/exp110/official_masks110.json.gz)
trained=/hy-tmp/exp110/formal
hard=(--negative-file /hy-tmp/exp111/mine25/negatives.json --rank-weight .25)

log() { printf '%s %s\n' "$(date -Iseconds)" "$*"; }

await_exit() {
  until test -s "$1"; do sleep 5; done
  test "$(cat "$1")" = 0
}

run() {
  local id=$1 rc
  shift
  if test -f "logs/$id.exit"; then
    return "$(cat "logs/$id.exit")"
  fi
  if test -e "runs/$id"; then
    log "BLOCKED $id existing incomplete output"
    return 1
  fi
  until test "$(nvidia-smi -i 0 --query-gpu=memory.used --format=csv,noheader,nounits)" -lt 500; do sleep 6; done
  log "START $id"
  python -u train_campaign.py "${base[@]}" "/hy-tmp/exp111/runs/$id" "$@" 9>&- > "logs/$id.log" 2>&1
  rc=$?
  printf '%s\n' "$rc" > "logs/$id.exit.part"
  mv "logs/$id.exit.part" "logs/$id.exit"
  log "DONE $id exit=$rc"
  return "$rc"
}

log "WAIT mine25"
if await_exit mine25.exit; then
  if run smoke_hard "${hard[@]}" --smoke; then
    run quick_hard "${hard[@]}" --quick-from "$trained/epoch2.pt"
    run quick_control --negative-file /hy-tmp/exp111/mine25/negatives.json --quick-from "$trained/epoch2.pt"
    run hard_11001 "${hard[@]}"
  fi
else
  log "BLOCKED hard configuration: mining failed"
fi

if run smoke_noalign --no-align --smoke; then
  run noalign_11001 --no-align
fi

run base_11002 --seed 11002
run base_11003 --seed 11003

if rival="$(python choose111.py challenger)"; then
  log "CHALLENGER $rival"
  for seed in 11002 11003; do
    if test "$rival" = hard; then
      run "hard_$seed" "${hard[@]}" --seed "$seed"
    else
      run "noalign_$seed" --no-align --seed "$seed"
    fi
  done
  if winner="$(python choose111.py expansion)"; then
    log "EXPANSION $winner"
    if await_exit assets50.exit; then
      data=(--records-root /hy-tmp/exp111/data50)
      case "$winner" in
        hard)
          if run mine50 "${data[@]}" --mine "$trained/epoch6.pt" --categories /hy-tmp/exp111/data50/categories50.json; then
            run expand50 "${data[@]}" --epoch-records 28387 --rank-weight .25 --negative-file /hy-tmp/exp111/runs/mine50/negatives.json
          fi
          ;;
        noalign) run expand50 "${data[@]}" --epoch-records 28387 --no-align ;;
        base) run expand50 "${data[@]}" --epoch-records 28387 ;;
      esac
    else
      log "BLOCKED 50% dataset restoration"
    fi
  fi
fi

python choose111.py summary
test -s runs/expand50/official_acc50.json || { log "CAMPAIGN_INCOMPLETE"; exit 1; }
log "CAMPAIGN_COMPLETE"
