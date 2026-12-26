#!/usr/bin/env bash
set -euo pipefail
cd /hy-tmp/exp111
export PATH=/usr/local/miniconda3/bin:$PATH TZ=Asia/Shanghai
read -r old_queue trainer < <(python - <<'PY'
from pathlib import Path
root = Path('/hy-tmp/exp111')
active = [line.split()[-1] for line in (root/'queue.log').read_text().splitlines() if ' START ' in line]
assert active[-1]=='hard_11001'
files = {}
for item in Path('/proc').iterdir():
    if not item.name.isdecimal():
        continue
    try:
        args = (item/'cmdline').read_bytes().split(b'\0')
        if b'queue111.sh' not in args and b'/hy-tmp/exp111/runs/hard_11001' not in args:
            continue
        status = dict(line.split(':',1) for line in (item/'status').read_text().splitlines() if ':' in line)
        files[int(item.name)] = (args,int(status['PPid']),(item/'cwd').resolve())
    except (OSError,ValueError,KeyError):
        continue
parents = [pid for pid,(argv,_,cwd) in files.items() if cwd==root and argv[:2]==[b'bash',b'queue111.sh']]
assert len(parents)==1
children = [pid for pid,(argv,ppid,_) in files.items() if ppid==parents[0]
            and b'train_campaign.py' in argv and b'/hy-tmp/exp111/runs/hard_11001' in argv]
assert len(children)==1
print(parents[0],children[0])
PY
)
kill -STOP "$old_queue"
trap 'kill -CONT "$old_queue" 2>/dev/null || true' EXIT
echo "DRAINING old_queue=$old_queue trainer=$trainer"
while test -r "/proc/$trainer/stat"; do
    if grep -q ') Z ' "/proc/$trainer/stat"; then break; fi
    sleep 4
done
python - <<'PY'
import json
from pathlib import Path
p = Path('runs/hard_11001')
assert len(json.loads((p/'history.json').read_bytes()))==6
assert len(json.loads((p/'official_acc50.json').read_bytes()))==8
exit_file = Path('logs/hard_11001.exit')
new = exit_file.with_suffix('.part')
new.write_text('0\n')
new.replace(exit_file)
PY
kill -TERM "$old_queue"
kill -CONT "$old_queue"
trap - EXIT
echo "DRAINED hard_11001; starting the measured-batch queue"
bash queue_fast111.sh
