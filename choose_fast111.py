"""Select variants using within-seed, same-batch development comparisons."""
import json
import sys
from statistics import mean
from choose111 import ROOT,SEEDS,result


def main():
    stage = sys.argv[1]
    destination = ROOT/('challenger.json' if stage=='challenger' else 'expansion.json')
    if stage=='challenger':
        paired = dict(hard=[11001],noalign=[11002])
    else:
        rival = json.loads((ROOT/'challenger.json').read_bytes())['winner']
        seeds = [11002,11003,11004] if rival=='noalign' else list(SEEDS)
        paired = dict(base=seeds)
        paired[rival] = seeds
    detail = {}
    for arm,seeds in paired.items():
        detail[arm] = {s:result(arm,s)-result('base',s) for s in seeds}
    delta = {arm:mean(vals.values()) for arm,vals in detail.items()}
    winner = max(delta,key=delta.get)
    destination.write_text(json.dumps(dict(winner=winner,paired_dev_deltas=detail,
                                           means=delta,expansion_seed=11002),indent=2))
    print(winner)


if __name__=='__main__':
    main()
