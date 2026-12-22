"""Run on the training host after each pilot. Export small aggregates, no images."""
import json,hashlib,statistics,math,sys
from pathlib import Path

def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda:f.read(2**20),b''):
            h.update(chunk)
    return h.hexdigest()

def analyze(root,arm):
    path=root/f'pilot-{arm}'
    score=json.loads((path/'val2.json').read_text())
    scan=json.loads((root/'scan93/scan.json').read_text())
    assert score['identity']['protocol']==scan['protocol']
    assert score['identity']['scan']==digest(root/'scan93/scan.json')
    assert score['epoch']==2 and score['identity']['arm']==arm and score['identity']['stage']=='pilot'
    assert score['identity']['seed']==93001 and len(score['schedule'])==2
    assert sum(s['n'] for s in score['splits'].values())==24554
    assert abs(score['macro']['old50']-87.151419)<.000001
    epochs=[]
    for epoch in (1,2):
        data=[json.loads(line) for line in (path/f'epoch{epoch}.jsonl').read_text().splitlines()]
        assert [d['step'] for d in data]==list(range((epoch-1)*710+1,epoch*710+1))
        assert all(math.isfinite(d[k]) for d in data for k in ('base','cross','norm','seconds'))
        assert all(d['eligible']==len(d['pairs']) for d in data)
        assert all(not d['cross'] for d in data if not d['eligible'] or arm=='B')
        pairs=[p for d in data for p in d['pairs']]
        for p in pairs:
            a,b,c,d=p['j']
            assert d>=.59999 and d-a>=.09999
            gp,gv=max(0,b-a+d-c),max(0,c-a+d-b)
            assert abs(p['w']-gp/(gp+gv))<.00002
        epochs.append(dict(epoch=epoch,updates=len(data),active_batches=sum(d['cross']>0 for d in data),
            eligible=len(pairs),images=len({p['image'] for p in pairs}),
            eligible_frac=len(pairs)/5676,below50=sum(p['j'][0]<.5 for p in pairs),
            p_mean=statistics.mean([p['w'] for p in pairs]) if pairs else None,
            p_high=sum(p['w']>=.6 for p in pairs),v_high=sum(p['w']<=.4 for p in pairs),
            base=statistics.mean(d['base'] for d in data),cross=statistics.mean(d['cross'] for d in data),
            sec=data[-1]['seconds'],peak_bytes=max(d['peak_bytes'] for d in data)))
    files={p.name:digest(p) for p in path.iterdir() if p.is_file()}
    out=dict(epochs=epochs,files=files,schedule=score['schedule'],macro=score['macro'])
    (root/f'audit-{arm}.json').write_text(json.dumps(out,indent=2,allow_nan=False))
    print(arm,[e['eligible'] for e in epochs],out['macro'])
    return out

if __name__=='__main__':
    root=Path(__file__).resolve().parent
    runs=[analyze(root,arm) for arm in sys.argv[1:] if arm in ('B','F','E')]
    assert len(runs)>0 and all(run['schedule']==runs[0]['schedule'] for run in runs)
    print('OK')
