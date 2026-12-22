import zipfile,io,pickle,hashlib,json,re,collections
from pathlib import Path
base=Path('/root/exp87')
arc=Path('ref_data_shuffled.zip')
assert hashlib.sha256(arc.read_bytes()).hexdigest()=='4df62cab07f30165921fd083450e5b16dbb9e013fd1fd2f35bed75158de13505'
z=zipfile.ZipFile(arc)
class Safe(pickle.Unpickler):
 def find_class(self,m,n): raise ValueError((m,n))
def load(f):
 with zipfile.ZipFile(io.BytesIO(z.read('ref_data_shuffled/'+f+'.pth'))) as a:
  return Safe(io.BytesIO(a.read(next(k for k in a.namelist() if k.endswith('data.pkl'))))).load()
def key(i,b,t):return int(i),tuple(round(float(v),5) for v in b),' '.join(t.lower().split())
def norm(rows):
 return [key(r[0][-16:-4],r[2],r[3]) for r in rows if r[0].startswith('COCO_')]
rgb={int(k):v for k,v in json.load(open(base/'checks/pixels/rgb.json')).items()}
db=json.load(open(base/'mixed87/inputs/instances_nogoogle.json'))
plan=json.load(open(base/'checks/pixels/indices.json'))
ev={}
for d in ['unc','unc+','gref_umd']:
 for s in ['val']+(['test'] if d=='gref_umd' else ['testA','testB']):
  k=d+'_'+s;rows=load('single_dataset/'+d+'/'+k);ev[k]=norm(rows);assert len(rows)==len(ev[k])
for s in ['val','test']:
 ev['mix_'+s]=norm(load('mixup_with_refc/mixup/mixup_'+s))
for s in ['val','test']:
 ev['all_'+s]=sum((v for k,v in ev.items() if '_'+s in k and not k.startswith('mix_')),[])
 ev['clean_'+s]=[key(r['image_id'],r['bbox'],q) for k,jj in plan.items() if k.startswith(s) for j in jj for r in [db[k][j]] for q in r['expressions']]
out={}
for name in ['mixup_with_refc','mixup_with_refc_referit']:
 a=load(name+'/mixup/mixup_train'); tr=norm(a)
 print(name,len(a),len(tr),next((str(r)[:80] for r in a if not r[0].startswith('COCO_')),None),flush=True)
 ids={r[0] for r in tr}; boxes={r[:2] for r in tr}; triples=set(tr)
 pixels={rgb[i] for i in ids if i in rgb}
 o=out[name]=dict(rows=len(a),coco=len(tr),images=len(ids),missing_rgb=len(ids-rgb.keys()),eval={})
 o['id_digest']=hashlib.sha256(str(sorted(ids)).encode()).hexdigest()
 for k,v in ev.items():
  vi={r[0] for r in v}
  o['eval'][k]=dict(n=len(v),shared_id=len(ids&vi),affected=sum(r[0] in ids for r in v),shared_box=len(boxes&{r[:2] for r in v}),shared_triple=len(triples&set(v)),shared_rgb=len(pixels&{rgb[i] for i in vi if i in rgb}),missing_rgb=len(vi-rgb.keys()))
 del a,tr,boxes,triples
Path('audit.json').write_text(json.dumps(out,indent=2))

