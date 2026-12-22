"""Make a private, local verification bundle for the hard pilot. Not for source publication."""
from stage_hard import APP,D,ROOT,REF,verify,digest,json
import zipfile,sys,tempfile,shutil,subprocess
from pathlib import Path

def main():
    verify()
    base=ROOT.parent/'tmp'
    out=base/'hard99-pilot-local.zip'
    protocol=json.loads((APP/'protocol99.json').read_bytes())
    paths=[D/'stage_hard.py']
    paths.extend(APP/k for k in ['pilot99.py','mass_loss.py','hard_pairs.py','protocol99.json','compare99.py','test_pilot99.py'])
    paths.extend(ROOT/'20261221-exp96/app'/k for k in protocol['sources'])
    paths.extend(REF/f'train{j}.json' for j in range(1,11))
    paths.extend(REF/f'val{j}.{kind}' for j in [2,6,10] for kind in ['pt','json'])
    assert len(paths)==len(set(paths))==34
    files={p.relative_to(ROOT).as_posix():digest(p) for p in paths}
    with zipfile.ZipFile(out.with_suffix('.part'),'w',compression=zipfile.ZIP_DEFLATED) as f:
        for p in paths:f.write(p,p.relative_to(ROOT).as_posix())
        f.writestr('files.json',json.dumps(files,indent=2)+'\n')
    out.with_suffix('.part').replace(out)
    with tempfile.TemporaryDirectory(dir=base) as tmp:
        root=Path(tmp)
        with zipfile.ZipFile(out) as f:
            assert set(f.namelist())==set(files)|{'files.json'} and f.testzip() is None
            f.extractall(root)
        entry=root/D.name/'stage_hard.py'
        subprocess.run([sys.executable,str(entry),'check'],check=True)
        subprocess.run([sys.executable,str(entry),'cpu','--assets',str(ROOT/'20261218-full90/app'),
            '--indices',str(ROOT/'20261220-exp92'),'--images',str(base/'scan99-images'),
            '--base',str(base/'cpu97')],check=True)
        sys.path.insert(0,str(entry.parent))
        # Replay a historical non-advancing training run through the score-only entry point.
        fake=root/'regression'/'exp99_hard'/'P'
        fake.mkdir(parents=True)
        other=ROOT/'20261221-exp97/result/R'
        for p in paths:
            if p.parent==REF:shutil.copyfile(other/p.name,fake/p.name)
        subprocess.run([sys.executable,str(entry),'score','--until','10','--assets',str(ROOT/'20261218-full90/app'),
                         '--output',str(fake.parent.parent)],check=True)
        evidence=json.loads((fake.parent/'paired10.json').read_bytes())
        assert round(evidence['delta']['acc50'],3)==-.254 and not evidence['pilot_criteria_met']
    meta=dict(files=len(paths),archive=out.name,sha256=digest(out),bytes=out.stat().st_size,
              source_and_schedule_checked=True,score_regression_97R=evidence['delta'],gpu_probe=False,
              weights_included=False,reference_predictions_included=True,training_started=False)
    (D/'bundle.json').write_text(json.dumps(meta,indent=2)+'\n')
    print(meta)
if __name__=='__main__':main()
