"""Explicit single-GPU pilot stages. No downloads, remote calls or automatic scaling."""
from pathlib import Path
import sys,subprocess,argparse,json,os,hashlib
D=Path(__file__).resolve().parent
ROOT=D.parent
APP=ROOT/'20261222-exp99-review'
REF=ROOT/'20261221-exp96/result/P'

def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda:f.read(1<<20),b''):h.update(chunk)
    return h.hexdigest()

def verify():
    manifest=ROOT/'files.json'
    if manifest.exists():
        files=json.loads(manifest.read_bytes())
        for name,expected in files.items():
            assert digest(ROOT/name)==expected,name
    protocol=json.loads((APP/'protocol99.json').read_bytes())
    for k,h in protocol['sources'].items():
        assert digest(ROOT/'20261221-exp96/app'/k)==h
    for e,h in enumerate(protocol['schedules'],1):
        assert json.loads((REF/f'train{e}.json').read_bytes())['schedule']==h
    for e in (2,6,10):
        assert json.loads((REF/f'val{e}.json').read_bytes())['macro']==protocol['baseline'][str(e)]
        assert (REF/f'val{e}.pt').is_file()
    print('Pilot sources, protocol and reference checked.',flush=True)

def compare(candidate,e,assets,dest):
    cmd=[sys.executable,str(APP/'compare99.py'),'--assets',str(assets),'--reference',str(REF),
         '--candidate',str(candidate),'--epoch',str(e)]
    res=json.loads(subprocess.check_output(cmd))
    if e==10:assert isinstance(res['pilot_criteria_met'],bool)
    dest.mkdir(exist_ok=True,parents=True)
    out=dest/f'paired{e}.json'
    tmp=out.with_suffix('.part')
    tmp.write_text(json.dumps(res,indent=2)+'\n')
    tmp.replace(out)
    print(e,res['delta'],res['ci95'],res.get('pilot_criteria_met','intermediate'),flush=True)
    return res

def main():
    if not __debug__:raise RuntimeError('Assertions required')
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=('check','cpu','images','probe','train','score'))
    p.add_argument('--until',type=int,choices=(2,6,10))
    p.add_argument('--output',type=Path,default=D/'runs')
    for k,v in [('assets',ROOT/'20261218-full90/app'),('indices',ROOT/'20261220-exp92'),
                ('base',ROOT.parent/'tmp/cpu97'),('images',ROOT.parent/'tmp/scan99-images')]:
        p.add_argument('--'+k,type=Path,default=v)
    a=p.parse_args()
    if (a.mode in ('train','score'))!=(a.until is not None):
        p.error('Only train and score require --until 2, 6 or 10')
    os.environ.update(OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
    verify()
    if a.mode=='check':return
    folder=a.output.resolve()/'exp99_hard'
    candidate=folder/'P'
    if a.mode=='train' and a.until>2:
        prev=2 if a.until==6 else 6
        assert (candidate/'last.pt').exists() and (candidate/f'val{prev}.pt').exists()
        earlier=compare(candidate,prev,a.assets,folder)
        if prev==6 and earlier['delta']['acc50']<-.5:
            raise SystemExit('Stopped at epoch 6 by the original pilot protocol.')
    if a.mode!='score':
        cmd=[sys.executable,'-u',str(APP/'pilot99.py'),a.mode,'--branch','hard']
        for name in ('assets','indices','base','images','output'):
            cmd.extend(['--'+name,str(getattr(a,name).resolve())])
        if a.until:cmd.extend(['--until',str(a.until)])
        subprocess.run(cmd,check=True)
    if a.until:
        res=compare(candidate,a.until,a.assets,folder)
        if a.until==6 and res['delta']['acc50']<-.5:print('STOP. Do not proceed to epoch 10.')
if __name__=='__main__':main()
