set -euo pipefail
cd /root/exp91
export PATH=/usr/local/miniconda3/bin:$PATH TZ=Asia/Shanghai OMP_NUM_THREADS=2 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
date
(cd app; sha256sum -c ../manifest)
echo '2c1a36fca14df4e1bb59d9857adf56cca0e90b61b95c6be99640f63ff0771d14  /hy-tmp/source90.tar'|sha256sum -c -
tar xf /hy-tmp/source90.tar app/inputs/instances_nogoogle.json
unzip -nq /hy-tmp/beit3.zip -d assets
echo '6bd34b5c94c5eb8f887756db0ac6c65e0a8ecc8d55fb08e3099e8f55838c1818  assets/beit3_base_indomain_patch16_224.pth' |sha256sum -c -
tar xzf /hy-tmp/runtime86.tar.gz -C assets --strip-components=2 exp82/runtime/
echo WAIT_IMAGES
until test -s /hy-tmp/mscoco2014.zip; do screen -ls|grep dl91mscoco >/dev/null || test -s /hy-tmp/mscoco2014.zip; sleep 3; done
date
cd app
python -u ../prepare91.py inputs/instances_nogoogle.json /hy-tmp/mscoco2014.zip ../images --output ../verified
echo 0 >../check.exit
date
python -u start91.py train --arm S --execute --checked ../verified

