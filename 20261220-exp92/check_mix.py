"""Local CPU only. Compare raw multisets using the verified stored ZIP member."""
from pathlib import Path
import io,pickle,zipfile,zlib,hashlib,json,struct,collections as c
P=Path(__file__).resolve().parent
base=P.parent/'20261218-full90'
arc=(base/'evidence/ref_data_shuffled.zip.partial').read_bytes()
start=1661621
assert arc[start:start+4]==b'PK\x03\x04'
nlen,xlen=struct.unpack_from('<HH',arc,start+26)
assert arc[start+30:start+30+nlen].endswith(b'/mixup_with_refc/mixup/mixup_train.pth')
begin=start+30+nlen+xlen
d=zlib.decompressobj(-15)
v=d.decompress(arc[begin:45171676])
crc,cl,ul=struct.unpack_from('<III',d.unused_data,4)
assert d.eof and len(v)==ul and zlib.crc32(v)==crc
assert hashlib.sha256(v).hexdigest()=='ae30c7079a4823908e02a731f34001500b26c984b801fd8c7c6b2037f3944a17'
del arc
class Safe(pickle.Unpickler):
 def find_class(self,m,n): raise ValueError((m,n))
with zipfile.ZipFile(io.BytesIO(v)) as a:
 rows=Safe(io.BytesIO(a.read(next(k for k in a.namelist() if k.endswith('/data.pkl'))))).load()
def key(i,b,t):return int(i),tuple(float(v) for v in b),t
tr=[key(r[0][-16:-4],r[2],r[3]) for r in rows if r[0].startswith('COCO_')]
assert len(tr)==len(rows)
del v,rows
ids={r[0] for r in tr}
assert hashlib.sha256(str(sorted(ids)).encode()).hexdigest()==json.loads((P.parent/'20261217-oneref88/audit.json').read_bytes())['mixup_with_refc']['id_digest']
db=json.loads((base/'app/inputs/instances_nogoogle.json').read_bytes())
indices=json.loads((base/'app/checks/indices.json').read_bytes())['train']
assert hashlib.sha256(json.dumps(indices,separators=(',',':')).encode()).hexdigest()==json.loads((P.parent/'20261218-full91/completed/identity.json').read_bytes())['train_indices']
I=set(db['train'][j]['image_id'] for j in indices)
evals={r['image_id'] for k,l in db.items() if k.startswith(('val','test')) for r in l}
assert not I&evals and ids-evals==I
orig=c.Counter(x for x in tr if x[0] not in evals)
ours=c.Counter(key(r['image_id'],r['bbox'],q) for j in indices for r in [db['train'][j]] for q in r['expressions'])
assert orig==ours
info=dict(original_rows=len(tr),original_images=len(ids),filtered_expressions=sum(orig.values()),filtered_images=len(I),raw_unique=len(orig),boxes=len(set(x[:2] for x in orig)),grouped=len(indices),multiplicities=c.Counter(len(db['train'][j]['expressions']) for j in indices),mismatches=0)
print(info)
(P/'mix.json').write_text(json.dumps(info,indent=2))
