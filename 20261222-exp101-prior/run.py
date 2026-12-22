from prepare import *
from model101 import Model
import numpy as np,sys
import torch.nn.functional as F

def image_tensor(a,path=None):
    with Image.open(path or cache/f"{a['image']:012d}.jpg") as im:
        im=im.convert('RGB')
        assert rgb(im)==a['digest']
        w,h=im.size
        r=384/max(w,h)
        W,H=round(w*r),round(h*r)
        arr=np.array(im.resize((W,H),Image.Resampling.BILINEAR))
    x=torch.from_numpy(arr).permute(2,0,1).float()/255.
    x=(x-x.new_tensor([.485,.456,.406])[:,None,None])/x.new_tensor([.229,.224,.225])[:,None,None]
    l,t=(384-W)//2,(384-H)//2
    return F.pad(x,(l,384-W-l,t,384-H-t))

def area(target):
    c,s=target[:,:2,None]*24,target[:,2:,None]*12
    grid=torch.arange(24)
    a=(torch.minimum(c+s,grid+1)-torch.maximum(c-s,grid)).clamp(0,1)
    return (a[:,1,:,None]*a[:,0,None,:]).flatten(1)

def norm(x):
    assert (x.sum(1)>0).all()
    return x/x.sum(1,keepdim=True)

@torch.inference_mode()
def main():
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    p=(cache/'plan.json').read_bytes()
    assert sha(p)=='58b8bcea6e4d131fe91417f2987d1c52411ce219442a54ba619006df07cdf416'
    rows=json.loads(p)['rows']
    m=Model()
    hist={k:load(source/('select_'+k+'.pt')) for k in splits}
    out=cache/'probes';out.mkdir(exist_ok=True)
    start=time.time()
    groups={}
    for i,a in enumerate(rows):
        if '--check' in sys.argv and i>=4:break
        groups.setdefault(a['image'],[]).append(i)
    print(len(groups),m.scale,m.bias)
    for j,(im,ids) in enumerate(groups.items()):
        path=out/f'{im}.json'
        if path.exists() and [v['id'] for v in json.loads(path.read_bytes())]==ids:continue
        def read(key):
            return torch.stack([hist[rows[i]['split']]['cache'][key][rows[i]['position']] for i in ids])
        old=torch.stack([hist[rows[i]['split']]['predictions']['edge84001'][rows[i]['position']] for i in ids])
        target,wh=read('target'),read('wh')
        x=image_tensor(rows[ids[0]])[None]
        f,s=m.encode(x.expand(len(ids)+1,-1,-1,-1),[rows[i]['text'] for i in ids]+['object'],torch.cat([wh,wh[:1]]))
        f,s,neutral=f[:-1],s[:-1],s[-1:]
        pool=(s*m.scale).softmax(1)
        coarse,base=m.predict(f,pool,wh,s)
        err=torch.stack([(v-o.reshape_as(v)).abs().amax(1) for v,o in [(s,read('scores')),(coarse,read('pred')),(base,old)]],1)
        if j%20==0 or '--check' in sys.argv or err.max()>.001:print(j,len(ids),round(time.time()-start,1),err.amax(0).tolist())
        if '--check' in sys.argv:continue
        fg=area(target)
        alt={'neutral':((s-.5*neutral)*m.scale).softmax(1),'within':norm(pool*fg),'uniform':norm(fg)}
        boxes={'archive':old,'base':base}
        for k,v in alt.items():boxes[k]=m.predict(f,v,wh,s)[1]
        ious={k:overlap(v,target) for k,v in boxes.items()}
        assert err.max()<.001 and torch.isfinite(torch.stack(list(ious.values()))).all(),(im,ids)
        result=[dict(id=i,err=err[q].tolist(),mass=float((pool[q]*fg[q]).sum()),
                 **{k:float(v[q]) for k,v in ious.items()}) for q,i in enumerate(ids)]
        tmp=path.with_suffix('.part');tmp.write_text(json.dumps(result));tmp.replace(path)
    print('seconds',time.time()-start)
if __name__=='__main__':main()
