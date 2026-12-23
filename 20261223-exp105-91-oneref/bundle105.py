"""Local only. Reuse 91 verbatim, verify all weights against the native 384 export."""
from pathlib import Path
import json,hashlib,sys,zipfile
D=Path(__file__).resolve().parent
R=D.parent
A=R/'20261218-full91'
S=R/'20261222-exp102-oneref'
T=R.parent/'tmp'
sys.path.insert(0,str(S))
import torch
from init102 import read_pack,POS,tensor_digest,adapt
def sha(p):
    with p.open('rb') as fd:return hashlib.file_digest(fd,'sha256').hexdigest()
def read(p):return json.loads(p.read_bytes())
if not __debug__:raise RuntimeError()
torch.set_num_threads(2)
weights=read_pack()
assert tensor_digest(weights)=='df474d130b556ef96d3e8ea1b5ef881442a49ce5c934ecd496adcb80b71ccf7e'
init=T/'exp103/init448.pt'
assert sha(init)=='7eaaa0076fd4e7993c8acfe479d283a4b18bdb1b9ca35468ecc2ee410252be64'
remote=torch.load(init,map_location='cpu',weights_only=True,mmap=True)['backbone']
assert set(remote)==set(weights) and len(remote)==491
assert all(torch.equal(remote[k],v) for k,v in adapt(weights,448).items())
assert weights[POS].shape==(579,768)
print('verified 490 identical tensors plus original 384 positions')
payload={}
def add(n,p,h=None):
    assert n not in payload and (not h or sha(p)==h),n
    payload[n]=p
for line in (A/'manifest').read_text().splitlines():
    h,f=line.split()
    add('app/'+f,A/'app'/f,h)
for f,h in read(A/'app/pins.json')['runtime_python_sha256'].items():
    add('assets/OneRef-master/'+f,T/'runtime78_compatible/OneRef-master'/f,h)
vocab='OneRef-master/models/vqkd/vqkd_teacher/clip/bpe_simple_vocab_16e6.txt.gz'
add('assets/'+vocab,T/'runtime78_compatible'/vocab)
add('identity91.json',A/'completed/identity.json')
add('manifest91',A/'manifest')
add('export102.json',S/'export.json')
add('reference91.json',A/'completed/history.json')
pos=T/'pos105.pt'
torch.save(weights[POS].contiguous().clone(),pos)
add('pos105.pt',pos)
with zipfile.ZipFile(D/'bundle105.zip','w',zipfile.ZIP_DEFLATED) as z:
    for n,p in payload.items():z.write(p,n)
    z.writestr('checks105.json',json.dumps({n:sha(p) for n,p in payload.items()},indent=2))
print(len(payload),sha(D/'bundle105.zip'))
