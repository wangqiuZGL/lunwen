import torch,json,hashlib
from run103 import *
def digest(s):
    h=hashlib.sha256()
    for k,v in sorted(s.items()):
        h.update(str((k,list(v.shape),str(v.dtype))).encode())
        h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()
torch.set_num_threads(1)
torch.manual_seed(95001)
net=PooledGround(D/'base').eval()
w=torch.load(D/'init448.pt',weights_only=True,map_location='cpu')['trainable']
cur=net.state_dict()
diff={k:float((v-w[k]).abs().max()) for k,v in cur.items() if not torch.equal(v,w[k])}
print('changed',len(diff),sorted(diff.items(),key=lambda kv:-kv[1])[:5],digest(cur))
c=Corpus(SimpleNamespace(assets=D/'data',indices=D/'data'))
spec=c.schedule('pilot',epoch=0,seed=95001)
b=next(iter(torch.utils.data.DataLoader(old.Samples(c,D/'images',spec=spec[:4]),batch_size=4)))
b['count']=4
with torch.no_grad():
    feats=[]
    for i in range(4):
        ls,w,pad=net.encoder(b['image'][i:i+1],b['text'][i:i+1],b['wh'][i:i+1])
        feats.append((*ls,w,pad))
    *ls,w,pad=[torch.cat(ts) for ts in zip(*feats)]
    out=net.readout(ls,w,pad,b['wh'])
    v,aux=pooled_loss(out,b,'P')
print('native',float(v),aux.tolist())
assert abs(float(v)-7.853808879852295)<1e-5
(D/'native.json').write_text(json.dumps(dict(digest=digest(cur),torch=str(torch.__version__),control=float(v),terms=aux.tolist(),diff=diff),indent=2))
