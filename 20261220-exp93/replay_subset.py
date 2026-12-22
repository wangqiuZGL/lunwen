"""Read-only error probe on locally available image pixels. Only clean validation rows."""
import json,sys,os,hashlib,time
from pathlib import Path
os.environ['CUDA_VISIBLE_DEVICES']=''
P=Path(__file__).resolve().parent
L=P.parent
E=L/'20261220-exp92'
sys.path.insert(0,str(E/'app92'))
from replay import C,A,SP
from frozen91 import Frozen91,read_weights,sha
from proposal92 import Proposals,overlap
from selector92 import Ranker,Gate
from data92 import VAL,load_image,box384,checked
from PIL import Image
import torch
torch.set_num_threads(4)
torch.set_grad_enabled(False)
b=E/'pilot_results'
ref=json.loads((b/'result2.json').read_bytes())
assert sha(b/'frozen2.pt')==ref['sha']
state=read_weights(b/'frozen2.pt')
assert state['run']==ref['run']
ids=json.loads((b/'identity.json').read_bytes())
assert all(sha(E/'app92'/k)==v for k,v in ids['code'].items())
db=checked(A/'inputs/instances_nogoogle.json')
plan=checked(A/'checks/indices.json')
rgb=checked(A/'checks/rgb.json')
want={db[k][j]['image_id'] for k in VAL for j in plan[k]}
files={}
for folder in [L/'20261206-author-error45/images',L/'20261208-errors65/images',L/'proposal28/audit30/images',L/'20261215-single82/val82/cases',L/'20261217-mixed87/inputs',L.parent/'tmp/jpeg87']:
 for f in sorted(folder.glob('COCO_train2014_*.jpg')):
    if not f.stem[-12:].isdigit():continue
    i=int(f.stem[-12:])
    if i not in want or i in files:continue
    with Image.open(f) as im:
        if hashlib.sha256(str(im.size).encode()+im.convert('RGB').tobytes()).hexdigest()==rgb[str(i)]:files[i]=f
old=Frozen91(C,SP)
model=Proposals().eval()
model.load_state_dict(state['model'])
rank,gate=Ranker().eval(),Gate().eval()
head=state['heads'][(84001,'group')]
rank.load_state_dict(head['rank'])
gate.load_state_dict(head['gate'])
records=[]
for k in VAL:
 pack=read_weights(C/('select_'+k+'.pt'))
 data=pack['cache']
 assert data['row'].tolist()==plan[k]
 rows=[db[k][j] for j in plan[k]]
 # Stratified diagnostic: first eligible A-failure per image with a distinct A success
 # and a B success. Take up to 16 triplets per split in image ID order. No 92 output used.
 from collections import defaultdict
 pool=defaultdict(list)
 for j,r in enumerate(rows):
    if r['image_id'] in files:pool[r['image_id']].append(j)
 p=pack['predictions']['edge84001']
 t=data['target']
 ok=overlap(p,t)>=.5
 indices=[]
 for im in sorted(pool):
    part=pool[im]
    for j in part:
        if ok[j]:continue
        aa=[v for v in part if ok[v] and rows[v]['bbox']==rows[j]['bbox'] and rows[v]['expressions'][0].lower().strip()!=rows[j]['expressions'][0].lower().strip()]
        bb=[v for v in part if ok[v] and rows[v]['category_id']==rows[j]['category_id'] and overlap(p[j],t[v])>=.5 and overlap(t[j],t[v])<.1]
        if aa and bb:
            indices.extend([j,aa[0],bb[0]])
            break
    if len(indices)>=48:break
 print(k,len(indices),'images',len(files),flush=True)
 for step in range(0,len(indices),6):
    ii=indices[step:step+6]
    sub=[rows[i] for i in ii]
    wh=data['wh'][ii]
    g=data['target'][ii]
    photos=torch.stack([load_image(files[r['image_id']],r,rgb[str(r['image_id'])]) for r in sub])
    f=old(photos,[r['expressions'][0] for r in sub],wh)
    base=f['base'][84001]
    diff=(base-pack['predictions']['edge84001'][ii]).abs().amax(1)
    y=model(f)
    boxes=y['boxes']
    feat=torch.cat([y['anchor'][84001],y['features']],1)
    z=rank(feat)
    prob=gate(feat,base,boxes,z).softmax(2)
    gain=prob[...,2]-prob[...,0]
    # Diagnostic only. Read each candidate with the old branch descriptor protocol.
    f2=dict(f,base={j:boxes[:,j] for j in range(8)})
    same=model(f2,range(8))
    equal=torch.cat([y['anchor'][84001]]+[same['anchor'][j] for j in range(8)],1)
    z2=rank(equal)
    iou=overlap(torch.cat([base[:,None],boxes],1),g[:,None])
    for h,j in enumerate(ii):
        others=[r for r in rows if r['image_id']==sub[h]['image_id']]
        ot=torch.stack([box384(r) for r in others])
        wrong=(overlap(f['coarse'][h],g[h])<.5)&((overlap(f['coarse'][h],ot)>=.5)&(overlap(g[h],ot)<.1)).any()
        records.append(dict(split=k,row=plan[k][j],image=sub[h]['image_id'],error=float(diff[h]),wrong=bool(wrong),
                            iou=iou[h].tolist(),ranks=z[h].tolist(),same_readout=z2[h].tolist(),
                            gain=gain[h].tolist(),proposal=y['score'][h].tolist()))
    if step%60==0:print('rows',len(records),flush=True)
    (P/'subset.json').write_text(json.dumps(records,separators=(',',':')))
print('DONE',len(records),flush=True)
