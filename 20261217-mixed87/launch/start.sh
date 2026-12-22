set -euo pipefail
cd /root/exp87
source paths87.sh
until grep -q 'Successfully installed' deps.log; do if grep -q '^ERROR' deps.log; then exit 2; fi; sleep 2; done
bash verify_deploy.sh
(cd assets/OneRef-master && python -c 'import eval,torch;print(torch.cuda.get_device_name())')
exec bash queue.sh
