"""Restore only the frozen train4096/dev2048 data and model used by the probe."""
import hashlib
import json
import zipfile
from pathlib import Path

import torch

root = Path('/hy-tmp/layerwise-20261127')
train = json.loads((root/'teacher_train18/manifest.json').read_text())
val = json.loads((root/'confirm05/manifest.json').read_text())
assert len(train) == 4096 and len(val) == 2048
assert not {r['image'] for r in train} & {r['image'] for r in val}
with zipfile.ZipFile(root/'splits.zip') as z:
    dest = root/'assets/splits/unc+/unc+_val.pth'
    # Keep archived full val ordering. Train loader replaces its images from full zip rows.
    if not dest.exists():
        dest.write_bytes(z.read('ref_data_shuffled/single_dataset/unc+/unc+_val.pth'))
needed = sorted({r['image'] for r in train+val})
dest = root/'assets/image_data/other/images/mscoco/images/train2014'
dest.mkdir(parents=True, exist_ok=True)
with zipfile.ZipFile(root/'images.zip') as z:
    members = {Path(n).name:n for n in z.namelist() if n.endswith('.jpg')}
    for name in needed:
        assert name == Path(name).name
        if not (dest/name).exists():
            (dest/name).write_bytes(z.read(members[name]))
model = root/'baseline_model_only.pth'
if not model.exists():
    checkpoint = torch.load(root/'best_checkpoint.pth', map_location='cpu')
    torch.save(dict(model=checkpoint['model'], epoch=checkpoint['epoch']), model)
result = dict(status='restored', train=4096, val=2048, unique_images=len(needed),
              model_sha256=hashlib.sha256(model.read_bytes()).hexdigest())
(root/'quality_routed_restore.json').write_text(json.dumps(result, indent=2))
print(json.dumps(result), flush=True)
