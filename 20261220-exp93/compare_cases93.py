"""Post hoc, saved clean-validation predictions only. No model inference."""
import json
import sys
from pathlib import Path
from collections import defaultdict

import torch
P=Path(__file__).absolute().parent
sys.path.insert(0,str(P/'app93'))
from data93 import VAL
from geometry93 import overlap
from frozen91 import read_weights

torch.set_num_threads(2)
arms=sys.argv[1:]
assert arms and all(k in ('B','E','F') for k in arms)
packs={k:read_weights(P/('pilot-'+k)/'val2.pt') for k in arms}
schedules=[x['schedule'] for x in packs.values()]
assert all(v==schedules[0] for v in schedules)
table=defaultdict(list)
for k in VAL:
    ref=read_weights(P/'base'/('select_'+k+'.pt'))
    gt=ref['cache']['target']
    boxes={'91':ref['predictions']['edge84001']}
    data={a:packs[a]['pred'][k] for a in arms}
    for arm,d in data.items():
        assert torch.equal(d['row'],ref['cache']['row'])
        torch.testing.assert_close(d['gt'],gt,atol=1e-6,rtol=0)
        boxes[arm]=d['box']
    gt=data[arms[0]]['gt']
    for a,b in [(a,'91') for a in arms]+[('F',a) for a in ('B','E') if a in arms and 'F' in arms]:
        left,right=boxes[a],boxes[b]
        table[a+'_'+b].append(torch.stack([overlap(left,gt),overlap(right,gt),
                                           overlap(left,right),(left-right).abs().amax(1)],1))
out={}
for name,parts in table.items():
    u,v,inter,delta=torch.cat(parts).T
    fixed,broken=(u>=.5)&(v<.5),(u<.5)&(v>=.5)
    changed=fixed|broken
    out[name]=dict(n=len(u),fixed=int(fixed.sum()),broken=int(broken.sum()),changed=int(changed.sum()),
                   near_reference=int((changed&((v-.5).abs()<=.05)).sum()),
                   ref_under_03_recovered=int((fixed&(v<.3)).sum()),
                   both_predictions_iou90=int((inter>=.9).sum()),
                   median_pair_iou=inter.median().item(),median_largest_coordinate_change_px=384*delta.median().item())
print(out)
(P/'cases93.json').write_text(json.dumps(out,indent=2))
