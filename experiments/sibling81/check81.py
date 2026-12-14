"""CPU integration using real images and controlled scores, without optimizer steps."""
import json,sys,random
from types import SimpleNamespace
import torch
from train81 import (HERE,prepare,schedule,stream_seed,DOMAIN,InstanceDataset79,
                     Collate79,Matched80,Batch80,order80,loss_parts,AuxiliaryInterface78)
from target_preserving_crop78 import TargetPreservingRandomSizeCrop
from sibling80 import transfer80
from torch.utils.data import DataLoader

def main():
    torch.set_num_threads(1)
    (path,spec,files,source,domain,_),idx=prepare(HERE.parent,HERE/'train_instance_index79.json')
    sys.path.insert(0,str(source))
    from datasets import build_dataset
    import datasets.transforms as nt
    from utils.misc import collate_fn
    from utils.loss_utils import one_ref_loss
    cfg=json.loads(files['config'].read_text())
    cfg.update(data_root=str((path.parent/spec['data_root']).resolve()),
               split_root=str((path.parent/spec['split_root']).resolve()),
               sentencepiece_model=str(files['spm']),device='cpu',distributed=False,
               enable_ref_mim=False,enable_ref_mlm=False,world_size=1)
    args=SimpleNamespace(**cfg)
    nt.RandomSizeCrop=lambda lo,hi:TargetPreservingRandomSizeCrop(lo,hi,nt.crop)
    native=build_dataset('train',args)
    native.images=[native.images[r['source_index']] for r in idx['rows']]
    total=0
    for e in range(10):
        cfg=schedule(e);micro=cfg['micro'];seed=stream_seed(DOMAIN,'sampler',e)
        order=list(range(len(native)))
        if e<2:random.Random(seed).shuffle(order)
        else:order=order80(idx,seed)
        assert sorted(order)==list(range(24125)) and micro*cfg['accumulation']==32
        total+=(len(order)+31)//32
        if e not in (0,2,9):continue
        ds=(InstanceDataset79 if e<2 else Matched80)(native,idx);ds.epoch=e
        loader=DataLoader(ds,batch_size=micro,sampler=order[:2*micro]+order[-5:],num_workers=2,
            collate_fn=(Collate79 if e<2 else Batch80)(collate_fn),
            generator=torch.Generator().manual_seed(stream_seed(DOMAIN,'worker_augmentation',e)))
        args.use_box_mask_constraints=e>=2
        rt=dict(args=args,model=SimpleNamespace(auxiliary78=AuxiliaryInterface78('N' if e<2 else 'S')),one_ref_loss=one_ref_loss)
        seen=0
        for batch,side in loader:
            _,texts,gt,mask=batch[:4];n=len(side)
            for text,m in zip(texts,side):
                assert text==native.images[by_source[m['source_index']]][3].lower()
            s=torch.zeros(n,576,requires_grad=True)
            parts,stats=loss_parts(rt,(gt.clone(),None,s,None),gt,mask,side)
            assert ('loss_sibling80' in parts)==(e>=2)
            loss=sum(parts.values());assert torch.isfinite(loss)
            if e>=2:
                assert stats['active']==0 and torch.isfinite(torch.autograd.grad(loss,s)[0]).all()
            seen+=n
        assert seen==2*micro+5
        print('native checked',e+1,seen,flush=True)
    assert total==7540
    w=torch.eye(2,576)
    side=[dict(phrase80=str(j),ann_ids=[1,2],polygon=w,box=w) for j in range(2)]
    s=torch.zeros(2,576);s[0,0]=.15;s[1,1]=.02;s.requires_grad_()
    p=torch.tensor([[.5,.5,.2,.2],[.1,.1,.2,.2]])
    gt=p[:1].repeat(2,1)
    terms,stats=loss_parts(rt,(p,None,s,None),gt,torch.zeros(2,1,384,384),side)
    grad=torch.autograd.grad(terms['loss_sibling80'],s)[0]
    assert stats['active']==1 and not grad[0].any() and grad[1,0]<0 and grad[1,1]>0
    p[0]=p[1];assert transfer80(s,p,gt,side)[1]['active']==0
    print('PASS planned updates',total,'actual updates 0')
if __name__=='__main__':
    by_source={r['source_index']:r['position'] for r in json.loads((HERE/'train_instance_index79.json').read_text())['rows']}
    main()
