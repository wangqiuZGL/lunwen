set -euo pipefail
cd /root/exp91
export PATH=/usr/local/miniconda3/bin:$PATH TZ=Asia/Shanghai OMP_NUM_THREADS=2 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
until test -s queue.exit; do sleep 15; done
test "$(cat queue.exit)" = 0
test -s full91_S_backup/full20/uploaded.json || test -s full91_S_backup/full20/verified.json
test ! -e full91_S/test.json
run=$(python -c "import json; h=json.load(open('full91_S/history.json')); assert [(x['stage'],x['epoch']) for x in h]==[(s,i+1) for s,n in [('warm',10),('full',20)] for i in range(n)]; print(json.load(open('full91_S/lock.json'))['id'])")
date
cd app
sha256sum -c ../manifest
python -u start91.py release --execute --arm S --release-id "$run"
cd ..
python summary91.py
date

