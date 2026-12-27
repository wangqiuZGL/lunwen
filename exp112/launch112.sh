#!/usr/bin/env bash
set -euo pipefail
cd /hy-tmp/exp112
exec 9>run.lock
flock -n 9
trap 'rc=$?; printf "%s\n" "$rc" > campaign.exit.part; mv campaign.exit.part campaign.exit' EXIT
export PATH=/usr/local/miniconda3/bin:$PATH
export CUDA_VISIBLE_DEVICES=0 TZ=Asia/Shanghai OMP_NUM_THREADS=2 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 WANDB_MODE=disabled
export PYTHONPATH=/hy-tmp/exp108/iv_lmdb:/hy-tmp/exp108/iv_compat:/hy-tmp/exp108/iv_extra:/hy-tmp/exp108/iv_deps:/hy-tmp/exp108/iv_det:/hy-tmp/exp108/iv_d2:/hy-tmp/exp107/deps
export LD_LIBRARY_PATH=/usr/local/cuda-11.8/lib64:${LD_LIBRARY_PATH:-}
args=(/hy-tmp/exp107 /hy-tmp/exp108/instance /hy-tmp/exp108/instance.pth /hy-tmp/exp110/official_masks110.json.gz)
common=(--seed 11001 --rank-weight .25
        --initial /hy-tmp/exp111/runs/hard_11001/epoch5.pt
        --negative-file /hy-tmp/exp111/mine25/negatives.json)
log() { printf '%s %s\n' "$(date -Iseconds)" "$*"; }
wait_for_gpu() {
    until read -r used < <(nvidia-smi -i 0 --query-gpu=memory.used --format=csv,noheader,nounits) &&
          (( used <= 2048 )); do sleep 5; done
}
log WAIT_FOR_GPU_HEADROOM
wait_for_gpu
log PROBE_START
python -u probe112.py 9>&-
read -r warm joint < <(python -c 'import json; p=json.load(open("batch_policy.json")); print(p["warm"]["batch"],p["joint"]["batch"])')
[[ $warm =~ ^[0-9]+$ && $joint =~ ^[0-9]+$ ]]
wait_for_gpu
log "FORMAL_START warm_batch=$warm joint_batch=$joint"
python -u train_joint112.py "${args[@]}" /hy-tmp/exp112/formal "${common[@]}" \
    --warm-batch "$warm" --joint-batch "$joint" 9>&- > train.log 2>&1
test -s formal/official_acc50.json
log CAMPAIGN_COMPLETE
