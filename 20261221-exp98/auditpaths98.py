"""No training, networking or threshold tuning. Read only 96/97 and clean validation archives."""
import os,sys,json,hashlib
from pathlib import Path
os.environ['CUDA_VISIBLE_DEVICES']=''
H=Path(__file__).resolve().parent
D=H.parent/'20261221-exp97'
A=D/'app'
sys.path.insert(0,str(A))
from compare97 import read,scores,torch,np,VAL,mean,clip,xy,overlap
from loss97 import targets
torch.set_num_threads(2)
rgb=read(A/'images96.json')
whs=read(A/'valwh97.json')
cats=read(A/'valcat97.json')
plan=read(A/'protocol96.json')
dirs=[A/'reference',D/'result/R']
orig=read(D/'result/compare_R_vs_reference.json')['results']
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
for f,h in read(A/'code97.json').items():assert sha(A/f)==h
for line in (D/'result/final97-R.sha256').read_text().splitlines():
    h,f=line.split()
    if f.startswith('R/'):assert sha(D/'result'/f)==h
for i in range(1,11):
    assert all(read(x/f'train{i}.json')['schedule']==plan['schedules'][i-1] for x in dirs)
