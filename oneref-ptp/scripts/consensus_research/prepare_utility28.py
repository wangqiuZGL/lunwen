"""Prepare train-image-disjoint utility data, one expression per image."""
import io,json,random,tarfile,zipfile,hashlib
from pathlib import Path
import torch
r=Path('/hy-tmp/layerwise-20261127')
with tarfile.open(r/'bootstrap.tar') as z:z.extractall(r)
with tarfile.open(r/'native_long.tar.gz') as z:
    wanted=['long_native21_seed42/final_model.pt','long_native21_seed42/protocol.json']
    for name in wanted:z.extract(name,r)
checkpoint=torch.load(r/'best_checkpoint.pth',map_location='cpu')
torch.save(dict(model=checkpoint['model'],epoch=checkpoint['epoch']),r/'baseline_model_only.pth')
old={row[0] for row in torch.load(r/'assets/splits/unc+/unc+_train.pth')}
recent={m['image'] for m in json.loads((r/'prior_train4096.json').read_text())}
with zipfile.ZipFile(r/'splits.zip') as z:
    rows=torch.load(io.BytesIO(z.read('ref_data_shuffled/single_dataset/unc+/unc+_train.pth')))
groups={}
for i,row in enumerate(rows):
    if row[0] not in old|recent:groups.setdefault(str(row[0]),[]).append(i)
images=sorted(groups);random.Random(20261202).shuffle(images)
manifest=[]
for pos,image in enumerate(images):
    rng=random.Random(image+'utility28');i=rng.choice(groups[image]);group='train' if pos<len(images)//2 else 'calibration' if pos<len(images)*8//10 else 'diagnostic'
    manifest.append(dict(source_index=i,image=image,phrase=str(rows[i][3]),group=group))
assert not {m['image'] for m in manifest}&(old|recent)
assert len(manifest)==len({m['image'] for m in manifest})
(r/'utility28_manifest.json').write_text(json.dumps(manifest))
report=dict(unseen_images=len(images),excluded_old_images=len(old),excluded_recent_images=len(recent),
    groups={g:sum(m['group']==g for m in manifest) for g in ['train','calibration','diagnostic']},
    expression_selection='One random expression per image, fixed seed, no GT/outcome filtering',
    checkpoint_sha256=hashlib.sha256((r/'long_native21_seed42/final_model.pt').read_bytes()).hexdigest())
(r/'utility28_preparation.json').write_text(json.dumps(report,indent=2));print(json.dumps(report))
