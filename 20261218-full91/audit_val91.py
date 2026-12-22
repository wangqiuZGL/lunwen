import torch,json,sys,pathlib,collections
P=pathlib.Path
sys.path.insert(0,'app')
from readout82 import iou,xy
torch.set_num_threads(3)
root=P('completed')
db=json.loads(P('../20261218-full90/app/inputs/instances_nogoogle.json').read_bytes())
out={}
for k,v in json.loads((root/'val.json').read_bytes()).items():
 pack=torch.load(root/('select_'+k+'.pt'),map_location='cpu',weights_only=True)
 d=pack['cache'];t=d['target'];p=d['pred'];s=iou(p,t)
 assert abs(float((s>=.5).sum())*100/len(s)-v['coarse']['acc50'])<1e-5
 groups=collections.defaultdict(list)
 for i,j in enumerate(d['row'].tolist()):groups[db[k][j]['image_id']].append(i)
 wrong=torch.zeros(len(s),dtype=torch.bool)
 for g in groups.values():
  u=torch.tensor(g);a=u.repeat_interleave(len(g));b=u.repeat(len(g))
  hits=(iou(p[a],t[b])>=.5)&(iou(t[a],t[b])<.1)
  wrong[a[hits]]=True
 wrong &= s<.5
 grid=(torch.arange(24)+.5)/24
 y,x=torch.meshgrid(grid,grid,indexing='ij')
 point=torch.stack((x.flatten(),y.flatten()),1)
 l,r=xy(t).chunk(2,dim=1)
 valid=(384*d['wh'].double()/d['wh'].amax(1,keepdim=True)).round()
 low=((384-valid)//2)/384
 mask=((point>=low[:,None])&(point<(low+valid/384)[:,None])).all(-1)
 scores=d['scores'].float().masked_fill(~mask,-1e9)
 answer={}
 for j in range(3):
  top=scores.argmax(1)
  pos=point[top]
  hit=((pos>=l)&(pos<=r)).all(1)
  if j==0:found=hit
  else:found|=hit
  answer['peak'+str(j+1)]=int((found&wrong).sum())
  scores[(point-pos[:,None]).abs().amax(-1)<2.5/24]=-1e9
 for key,m in [('correct',s>=.5),('other_object',wrong),('near',(~wrong)&(s>=.3)&(s<.5)),('other',(~wrong)&(s<.3))]:
  counts=[]
  for seed in [84001,84002,84003]:
   z=iou(pack['predictions']['edge'+str(seed)],t)
   assert abs(int((z>=.5).sum())*100/len(z)-v['edge'+str(seed)]['acc50'])<1e-5
   counts.append(int(((z>=.5)&m).sum()))
  answer[key]=[int(m.sum()),counts]
 out[k]=answer
 print(k,answer)
(root/'error_audit.json').write_text(json.dumps(out,indent=2))
