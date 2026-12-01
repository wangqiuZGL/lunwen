"""Fixed development gate; never selects steps, seeds or test thresholds."""
import json
from pathlib import Path

r = Path('/hy-tmp/layerwise-20261127')
d = json.loads((r/'quality_routed23/results.json').read_text())
assert d['status'] == 'completed'
decision = {}
qualified = []
for arm in ('accepted_only', 'strict_quality'):
    deltas = [{k:d['results'][f'{arm}_{s}']['final'][k]-d['results'][f'native_{s}']['final'][k]
               for k in ('acc50', 'acc75', 'miou')} for s in (42,43)]
    passed = (sum(x['acc50'] for x in deltas)/2 >= .3 and
              all(x['acc50'] >= 0 for x in deltas) and
              not all(x['acc75'] < 0 for x in deltas) and
              not all(x['miou'] < 0 for x in deltas))
    decision[arm] = dict(deltas_vs_native=deltas, qualifies_for_full_val=passed)
    if passed:
        qualified.append(arm)
(r/'quality_routed23/decision.json').write_text(json.dumps(decision, indent=2))
print(' '.join(qualified))
