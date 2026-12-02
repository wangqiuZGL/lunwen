"""CPU checks before promoting/accepting an ROI cache; no model fitting."""
import argparse,json
from pathlib import Path
import torch

p=argparse.ArgumentParser();p.add_argument('folder',type=Path);p.add_argument('reference',type=Path);a=p.parse_args();torch.set_num_threads(4)
d=torch.load(a.folder/'predictions.pt',map_location='cpu');reference=torch.load(a.reference,map_location='cpu');v=torch.load(a.folder/'visual_cache.pt',map_location='cpu')
errors={}
for key in ['original','flip']:
    errors[key]=float((d['pred'][key]-reference['pred'][key]).abs().max())
    assert errors[key]<1e-5,errors
assert torch.equal(d['target'],reference['target'])
adv=d['score_advantage'];needed=torch.where((d['agreement']<.5)&~d['skip']&~((adv>.02).all(-1)|(adv<-.02).all(-1)))[0]
ids=v['cache_index'];assert len(ids)==len(set(ids.tolist()))
assert set(needed.tolist())<=set(ids.tolist())
assert tuple(v['regions'].shape[1:])==(2,2,2,4,768)
assert tuple(v['text_cls'].shape[1:])==(2,768)
assert len(v['regions'])==len(ids)==len(v['text_cls'])
assert torch.isfinite(v['regions']).all() and torch.isfinite(v['text_cls']).all()
report=dict(status='passed',samples=len(d['target']),cached_conflicts=len(ids),canonical_unresolved=len(needed),prediction_errors=errors,all_eligible_features_present=True)
(a.folder/'cache_check.json').write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)
