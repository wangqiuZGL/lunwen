"""Freeze comparisons and the data-expansion choice from development results."""
import argparse
import json
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent
RUNS = ROOT/'runs'
BASE = Path('/hy-tmp/exp110/formal')
SEEDS = (11001,11002,11003)


def peak(directory):
    history = json.loads((directory/'history.json').read_bytes())
    assert [r['epoch'] for r in history]==list(range(1,7))
    epoch = max(history,key=lambda e: mean(v['exp110']/v['n'] for v in e['results'].values()))
    return 100*mean(v['exp110']/v['n'] for v in epoch['results'].values())


def result(variant,seed):
    return peak(BASE if (variant,seed)==('base',11001) else RUNS/f'{variant}_{seed}')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('stage',choices=('challenger','expansion','summary'))
    stage = parser.parse_args().stage
    challenger = ROOT/'challenger.json'
    expansion = ROOT/'expansion.json'
    if stage=='challenger':
        groups = {k:result(k,11001) for k in ('hard','noalign')}
        winner = max(groups,key=groups.get)
        record = dict(winner=winner,development_macro=groups,baseline=round(result('base',11001),8))
        challenger.write_text(json.dumps(record,indent=2))
    elif stage=='expansion':
        rival = json.loads(challenger.read_bytes())['winner']
        groups = {k:[result(k,s) for s in SEEDS] for k in ('base',rival)}
        winner = max(groups,key=lambda k:mean(groups[k]))
        record = dict(winner=winner,development_macro_by_seed=groups,
                      means={k:mean(v) for k,v in groups.items()})
        expansion.write_text(json.dumps(record,indent=2))
    else:
        report = {}
        for d in sorted(RUNS.iterdir()):
            f = d/'official_acc50.json'
            if f.exists():
                observed = json.loads(f.read_bytes())
                report[d.name] = {k:100*r['exp110']/r['n'] for k,r in observed.items()}
        (ROOT/'campaign_summary.json').write_text(json.dumps(report,indent=2))
        return
    print(record['winner'])


if __name__=='__main__':
    main()
