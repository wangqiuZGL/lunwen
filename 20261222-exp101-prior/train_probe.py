"""64 fixed train images. Cache only usable training pairs, no updates."""
from run import *
from collections import defaultdict

def gt(rec):
    x,y,w,h=rec['bbox']
    W,H=rec['width'],rec['height']
    r=384/max(W,H)
    p=torch.tensor([x,y,x+w,y+h])*r
    p+=torch.tensor([(384-round(W*r))//2,(384-round(H*r))//2]*2)
    return torch.cat(((p[:2]+p[2:])*.5,p[2:]-p[:2]))/384

@torch.no_grad()
def main():
    torch.set_num_threads(4);torch.set_num_interop_threads(1)
    rows=json.loads((root/'20261221-exp98/result/scan_rows.json').read_bytes())['rows']
    grouped=defaultdict(list)
    for i,j,q,*_ in rows:grouped[i].append((j,q))
    assets=root/'20261218-full90/app'
    data=(assets/'inputs/instances_nogoogle.json').read_bytes()
    assert sha(data)=='b5760bc94c56840929129a3273f84638915c79f062ad242b47a64b87cc95f9a7'
    db=json.loads(data);del data
    idx=json.loads((assets/'checks/indices.json').read_bytes())
    train=set(idx['train'])
    rgbindex=json.loads((assets/'checks/rgb.json').read_bytes())
    blocked={rgbindex[str(db[s][j]['image_id'])] for s in idx if s!='train' for j in idx[s]}
    for k in splits:
        c=load(source/('select_'+k+'.pt'))['cache']
        err=max((gt(db[k][j])-c['target'][a]).abs().max().item() for a,j in enumerate(idx[k][:100]))
        print(k,err)
        assert err<1e-5
    db=db['train']
    m=Model()
    folder=cache/'train';folder.mkdir(exist_ok=True)
    start=time.time()
    chosen=list(grouped.items())[:64]
    eligible=miss=0
    for idx1,(i,keys) in enumerate(chosen):
        path=folder/f'{i}.pt'
        assert len(keys)==4 and all(j in train for j,q in keys)
        digest=rgbindex[str(i)]
        assert digest not in blocked
        rec=[db[j] for j,q in keys]
        assert all(t['image_id']==i for t in rec)
        texts=[db[j]['expressions'][q].lower() for j,q in keys]
        for j in [0,2]:
            assert all(rec[j][k]==rec[j+1][k] for k in ['bbox','category_id','mask'])
            assert ' '.join(texts[j].split())!=' '.join(texts[j+1].split())
        if path.exists():
            a=load(path);assert a['keys']==keys
        else:
            img=root.parent/'tmp/scan99-images'/f'COCO_train2014_{i:012d}.jpg'
            x=image_tensor(dict(image=i,digest=digest),img)
            wh=torch.tensor([[v['width'],v['height']] for v in rec])
            target=torch.stack([gt(v) for v in rec])
            f,s=m.encode(x[None].expand(4,-1,-1,-1),texts,wh)
            z=s*m.scale
            coarse,final=m.predict(f,z.softmax(1),wh,s)
            iou=overlap(final,target)
            assert torch.isfinite(iou).all()
            pairs=[]
            for j in range(4):
                if iou[j]<.5 and iou[j^1]>=.75:
                    pairs.append(dict(z=z[[j,j^1]].clone(),f=f[[j,j^1]].clone(),target=target[j:j+1].clone(),
                                    iou=iou[[j,j^1]].clone(),wh=wh[j:j+1].clone()))
            a=dict(keys=keys,miss=int((iou<.5).sum()),pairs=pairs)
            tmp=path.with_suffix('.part');torch.save(a,tmp);tmp.replace(path)
        miss+=a['miss'];eligible+=len(a['pairs'])
        if idx1%16==0:print(idx1,miss,eligible,time.time()-start)
    (cache/'training.json').write_text(json.dumps([i for i,_ in chosen]))
    print('64 images',miss,eligible,time.time()-start)
if __name__=='__main__':main()
