import struct,io,pickle,collections,zlib,json
from pathlib import Path
class Args:pass
def tensor(storage,offset,size,*args):return list(size)
class Meta(pickle.Unpickler):
 def persistent_load(self,v):return None
 def find_class(self,m,n):
  return {('torch','FloatStorage'):None,('torch','LongStorage'):None,('argparse','Namespace'):Args,('collections','OrderedDict'):collections.OrderedDict,('torch._utils','_rebuild_tensor_v2'):tensor}[(m,n)]
def payload(d):
 assert d[:4]==b'PK\x03\x04'
 return d[30+sum(struct.unpack_from('<HH',d,26)):]
for name in ['rec','final']:
 d=Path(name+'.head').read_bytes()
 if name=='final':d=zlib.decompressobj(-15).decompress(payload(d),2000000)
 m=Meta(io.BytesIO(payload(d))).load()
 a=vars(m['args'])
 print(name,list(m),m.get('epoch'),len(m['model']))
 print({k:v for k,v in a.items() if k in 'split_root dataset model max_query_len imsize epochs batch_size enable_mrefm use_regress_box enable_dynamic_mim use_box_mask_constraints enable_seg_mask world_size'.split()})
 print(list(m['model'])[-12:])
 Path(name+'.json').write_text(json.dumps(dict(epoch=m.get('epoch'),init_parent=Path(a['finetune']).parent.name,val_accu=m.get('val_accu'),args={k:a[k] for k in 'dataset model max_query_len imsize epochs batch_size enable_mrefm use_regress_box enable_dynamic_mim use_box_mask_constraints enable_seg_mask world_size enable_mlm enable_mim enable_mrm use_mask_loss use_csc_constrain_loss'.split() if k in a},split_folder=Path(a['split_root']).name,model=m['model']),indent=2))

r=json.load(open('runtime.json'))
for n in ['rec','final']:
 a=json.load(open(n+'.json'))['model']
 assert set(r)-set(a)=={'auxiliary78.log_scale','auxiliary78.bias'}
 assert set(a)-set(r)==({'mim_head.bias','mim_head.weight','mlm_head.bias','mlm_head.weight'} if n=='rec' else set())
 assert all(a[k]==r[k] for k in r.keys()&a.keys())
 print(n,'matched',len(r.keys()&a.keys()),'backbone',sum(k.startswith('beit3.') for k in r))

