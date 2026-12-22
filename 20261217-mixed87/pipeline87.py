"""Mixed training data and two-stage inference. No optimizer updates here."""
import torch
from torch.utils.data import DataLoader,Dataset
from PIL import Image
from data87 import name,rle,coco,require,pairs_for
from readout82 import iou
from auxiliary_interface78 import stream_seed

class Mixed87(Dataset):
    def __init__(self,db,key,pairs,images,transform,supervision):
        self.rows=db[key]
        self.pairs=pairs
        self.images=images
        self.transform=transform
        self.supervision=supervision
    def __len__(self):return len(self.pairs)
    def __getitem__(self,i):
        j,q=self.pairs[i]
        r=self.rows[j]
        with Image.open(self.images/name(r['image_id'])) as f:
            image=f.convert('RGB')
        require(image.size==(r['width'],r['height']),'image size mismatch')
        x,y,w,h=r['bbox']
        box=torch.tensor([x,y,x+w,y+h],dtype=torch.float32)
        box[::2].clamp_(0,image.width)
        box[1::2].clamp_(0,image.height)
        if self.supervision=='mask':
            m=torch.from_numpy(coco.decode(rle(r)).copy()).bool().unsqueeze(0)
        else:
            m=torch.zeros((1,image.height,image.width),dtype=torch.bool)
            if self.supervision=='box':
                l,t,b,bt=box.round().int().tolist()
                m[:,t:bt,l:b]=True
        data=self.transform(dict(img=image,box=box,text=r['expressions'][q].lower(),obj_mask=m))
        return (data['img'],data['mask'],data['text'],data['box'],data['obj_mask'],
                torch.tensor(image.size),j,q)

def collate(rows):
    from utils.misc import NestedTensor
    img,pad,text,box,obj,wh,j,q=zip(*rows)
    return (NestedTensor(torch.stack(img),torch.stack(pad)),text,torch.stack(box),torch.stack(obj),
            torch.stack(wh),torch.tensor(j),torch.tensor(q))

def loader(ctx,key,epoch=None,batch=32):
    from datasets import make_transforms
    train=epoch is not None
    pairs=pairs_for(ctx.db,key,ctx.plan[key],epoch,ctx.seed)
    if epoch is None and key=='train' and ctx.data!='mixed':
        pairs=pairs_for(ctx.db,key,ctx.plan[key],10001,ctx.seed)
    ds=Mixed87(ctx.db,key,pairs,ctx.images,make_transforms(ctx.runtime['args'],'train' if train else 'val'),
               ctx.supervision if train else 'none')
    return DataLoader(ds,batch_size=batch,num_workers=ctx.workers,collate_fn=collate,pin_memory=True,
                      generator=torch.Generator().manual_seed(stream_seed(ctx.seed,'data',epoch or 0)))

def metrics(pred,t):
    require(pred.shape==t.shape and torch.isfinite(pred).all() and torch.isfinite(t).all() and (t[:,2:]>0).all(),'bad predictions or targets')
    z=iou(pred,t)
    return dict(acc50=100*int((z>=.5).sum())/len(z),acc75=100*int((z>=.75).sum())/len(z),
                miou=float(z.double().mean()*100),n=len(z))

@torch.no_grad()
def collect(ctx,key,features=False):
    model=ctx.runtime['model']
    model.eval()
    aux=model.auxiliary78
    buf={}
    original=aux.pool_weights
    def capture(s):
        buf['scores']=s.detach()
        return original(s)
    if features:aux.pool_weights=capture
    batches=loader(ctx,key,batch=ctx.infer_batch)
    fields={k:[] for k in ['pred','target','wh','row','query']}
    if features:fields['scores']=[]
    try:
        for image,text,t,_,wh,j,q in batches:
            image=image.to('cuda')
            p=model(image.tensors,image.mask,text)[0]
            for k,v in zip(fields.keys(),(p,t,wh,j,q)):
                fields[k].append(v.cpu())
            if features:fields['scores'].append(buf.pop('scores').cpu())
    finally:
        if features:aux.pool_weights=original
    d={k:torch.cat(v) for k,v in fields.items()}
    require(list(zip(d['row'].tolist(),d['query'].tolist()))==batches.dataset.pairs,'incomplete inference')
    if features:
        require(d['scores'].shape==(len(d['pred']),576) and torch.isfinite(d['scores']).all(),'response shape')
        d['scale']=float(aux.positive_scale()) if aux.log_scale is not None else 1.
        d['bias']=float(aux.bias) if aux.bias is not None else 0.
    return d

