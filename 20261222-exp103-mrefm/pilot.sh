#!/usr/bin/env bash
set -euo pipefail
cd /root/exp103
export PATH=/usr/local/miniconda3/bin:$PATH PYTHONPATH=/root/exp103/deps
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
trap 'echo $? > pilot.exit' EXIT
date -u
stage=${1:?specify_epoch}
case "$stage" in 2|6|10) ;; *) exit 12;; esac
if [[ "$stage" == 2 ]]; then
  for ((i=0;i<240;i++)); do
    if [[ -f init448.pt.upload && $(stat -c %s init448.pt.upload) == 919129728 ]]; then
      echo "7eaaa0076fd4e7993c8acfe479d283a4b18bdb1b9ca35468ecc2ee410252be64  init448.pt.upload" | sha256sum --check -
      if [[ ! -e init448.pt ]]; then ln init448.pt.upload init448.pt; fi
    fi
    if [[ -f init448.pt && -f base/beit3_base_indomain_patch16_224.pth ]] && [[ $(find images -name '*.jpg' | wc -l) == 7446 ]]; then break; fi
    if ((i%12==0)); then echo "pending $(date -u) $(find images -name '*.jpg' | wc -l) images"; fi
    sleep 15
  done
fi
echo "08a595871f5d12abd6fa6c9e371e66f938433cd4161ed1b7f33453b17824a678  pins.json" | sha256sum --check -
test -f init448.pt && test -f base/beit3_base_indomain_patch16_224.pth
test "$(find images -name '*.jpg'|wc -l)" = 7446
test "$(nvidia-smi -i 0 --query-gpu=memory.used --format=csv,noheader,nounits)" -lt 500
date -u
python -u run103.py "$stage" 2>&1 | tee -a "train$stage.log"
date -u
