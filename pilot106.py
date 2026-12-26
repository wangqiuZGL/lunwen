"""Frozen OneRef-B, four proposals, and an Acc@0.5 validation pilot."""
import argparse
import gzip
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image
from pycocotools import mask as coco

from instance_readout import InstanceReadout, readout_loss

ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'oneref'))
import eval as native
from datasets import make_transforms
from timm import create_model

VALIDATION = ('val_refcocoplus_unc','val_refcocog_umd')
SEED = 95001
GRID = 24
SIZE = 384
COUNT = 4


def corners(box):
    half = box[...,2:] / 2
    return torch.cat((box[...,:2]-half,box[...,:2]+half),-1)


def score_iou(box,target):
    a,b = corners(box).clamp(0,1),corners(target)
    union_lo = torch.maximum(a[...,:2],b[...,:2])
    union_hi = torch.minimum(a[...,2:],b[...,2:])
    inter = (union_hi-union_lo).clamp_min(0).prod(-1)
    union = (a[...,2:]-a[...,:2]).prod(-1)+(b[...,2:]-b[...,:2]).prod(-1)-inter
    return inter/union.clamp_min(1e-12)


def canvas(row):
    width,height = row['width'],row['height']
    scale = SIZE/max(width,height)
    w,h = round(width*scale),round(height*scale)
    return w,h,(SIZE-w)//2,(SIZE-h)//2


def read_mask(row):
    h,w = row['height'],row['width']
    encoded = row['mask']
    if isinstance(encoded,list):
        encoded = coco.merge(coco.frPyObjects(encoded,h,w))
    elif isinstance(encoded['counts'],list):
        encoded = coco.frPyObjects(encoded,h,w)
    mask = torch.from_numpy(coco.decode(encoded).copy()).float()
    w,h,l,t = canvas(row)
    mask = F.interpolate(mask[None,None],size=(h,w),mode='area')
    return F.avg_pool2d(F.pad(mask,(l,SIZE-w-l,t,SIZE-h-t)),16).flatten()


def patch_valid(pad):
    centers = torch.arange(GRID)*16+8
    return (~pad[centers[:,None],centers[None,:]]).reshape(-1)


class Samples(torch.utils.data.Dataset):
    def __init__(self, rows, transforms, training):
        self.rows = rows
        self.transforms = transforms
        self.training = training
        self.objects = defaultdict(dict)
        if training:
            for r in rows:
                self.objects[r['image_id']].setdefault(tuple(r['bbox']),r)
        centers = (torch.arange(GRID)+.5)/GRID
        y,x = torch.meshgrid(centers,centers,indexing='ij')
        self.coordinates = torch.stack((x,y),-1).reshape(-1,2)

    def labels(self,row,valid):
        masks = torch.zeros(COUNT,GRID**2)
        centers = torch.full((COUNT,),-1,dtype=torch.long)
        referred = torch.zeros(COUNT,dtype=torch.bool)
        center_targets = torch.zeros(GRID**2)
        seen = set()
        alternatives = [r for k,r in self.objects[row['image_id']].items() if k!=tuple(row['bbox'])]
        for other in alternatives:
            assert other['width']==row['width'] and other['height']==row['height']
        for slot, rec in enumerate([row]+alternatives[:COUNT-1]):
            mask = read_mask(rec)
            support = (mask>.0)&valid
            if not support.any():
                continue
            weighted_center = (self.coordinates*mask[:,None]).sum(0) / mask.sum().clamp_min(1e-8)
            distance = (self.coordinates-weighted_center).square().sum(-1)
            seed = int(distance.masked_fill(~support,float('inf')).argmin())
            if seed in seen:
                continue
            seen.add(seed)
            centers[slot] = seed
            masks[slot] = mask
            referred[slot] = (slot==0)
            center_targets[seed] = 1.
        return dict(seeds=centers,masks=masks,referred=referred,center_targets=center_targets)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self,index):
        row = self.rows[index]
        path = ROOT/'images'/('COCO_train2014_%012d.jpg'%row['image_id'])
        with Image.open(path) as f:
            image = f.convert('RGB')
        assert image.size==(row['width'],row['height'])
        x,y,w,h = row['bbox']
        box = torch.tensor([x,y,x+w,y+h],dtype=torch.float32)
        box[::2].clamp_(0,image.width)
        box[1::2].clamp_(0,image.height)
        text = row['expressions'][row['q']].lower()
        transformed = self.transforms(dict(img=image,box=box,text=text,
                                             obj_mask=torch.zeros(1,image.height,image.width,dtype=torch.bool)))
        pad = transformed['mask'].bool()
        target = transformed['box']
        valid = patch_valid(pad)
        result = dict(image=transformed['img'],pad=pad,target=target,text=transformed['text'],
                      row=row['row'],valid=valid,image_id=row['image_id'])
        if self.training:
            result.update(self.labels(row,valid))
        if 'reference' in row:
            result.update(reference=torch.tensor(row['reference']),reference_gt=torch.tensor(row['reference_gt']))
        return result


class Encoder:
    def __init__(self):
        args = native.get_args_parser().parse_args([
            '--task','grounding','--dataset','unc','--imsize','384','--max_query_len','64',
            '--model','beit3_base_patch16_384','--sentencepiece_model',str(ROOT/'beit3.spm')])
        net = create_model(args.model+'_grounding',sys_args=args,pretrained=False,
                           drop_path_rate=args.drop_path,vocab_size=args.vocab_size,
                           checkpoint_activations=args.checkpoint_activations)
        pack = torch.load(ROOT/'weights/oneref.pth',map_location='cpu',weights_only=False)
        net.load_state_dict(pack['model'],strict=True)
        del pack
        self.net = net.eval().requires_grad_(False).cuda()
        self.transforms = make_transforms(args,'val')
        self.activations = {}
        for key in ('visu_proj','vision_head','language_head'):
            def record(module,inputs,output,key=key):
                self.activations[key] = output.detach()
            getattr(self.net,key).register_forward_hook(record)

    @torch.no_grad()
    def __call__(self,batch):
        self.activations.clear()
        prediction = self.net(batch['image'].cuda(),batch['pad'].cuda(),batch['text'])[0]
        features = self.activations['visu_proj'][:,1:]
        visual = F.normalize(self.activations['vision_head'],dim=-1)[:,1:]
        text = F.normalize(self.activations['language_head'],dim=-1)[:,:1]
        logits = (visual*text).sum(-1)
        reconstructed = self.net.bbox_embed((features*logits.softmax(-1)[...,None]).sum(1)).sigmoid()
        torch.testing.assert_close(reconstructed,prediction,atol=2e-6,rtol=1e-5)
        assert features.shape[1:]==(576,768)
        if 'reference' in batch:
            torch.testing.assert_close(batch['target'],batch['reference_gt'],atol=1e-6,rtol=1e-5)
            torch.testing.assert_close(prediction.cpu(),batch['reference'],atol=.001,rtol=1e-4)
        return features,logits,prediction


def make_cache(encoder,rows,name,batch_size,out,smoke):
    out.mkdir(exist_ok=True)
    dataset = Samples(rows,encoder.transforms,name=='train')
    loader = torch.utils.data.DataLoader(dataset,batch_size=batch_size,num_workers=2 if smoke else 8)
    files = []
    for i,batch in enumerate(loader):
        features,logits,base = encoder(batch)
        compact = {k:v for k,v in batch.items() if k not in ('image','pad','text','reference','reference_gt')}
        compact.update(tokens=features.cpu().half(),logits=logits.cpu(),base=base.cpu())
        path = out/f'{name}_{i:04d}.pt'
        torch.save(compact,path)
        files.append(path)
        if i%25==0 or i+1==len(loader):
            print('CACHE',name,i+1,len(loader),flush=True)
    return files


def gpu_batch(path):
    return {k:v.cuda() for k,v in torch.load(path,weights_only=True,map_location='cpu').items()}


def propose(model,box_head,batch,training=False):
    out = model(batch['tokens'].float(),batch['logits'],batch['valid'],box_head,
                seed_indices=batch['seeds'] if training else None)
    out['base_box'] = batch['base']
    return out


def selector_loss(output,target):
    """Label predicted candidates with the same IoU convention as evaluation."""
    with torch.no_grad():
        base_hit = score_iou(output['base_box'],target)[:,None] >= .5
        candidate_hit = score_iou(output['local_box'],target[:,None]) >= .5
        better = (candidate_hit & ~base_hit).float()
        weight = torch.where(candidate_hit != base_hit,1.,.25)*output['usable']
    values = F.binary_cross_entropy_with_logits(output['switch_logits'],better,reduction='none')
    return (values*weight).sum()/weight.sum().clamp_min(1)


@torch.no_grad()
def evaluate(model,box_head,paths):
    fields = defaultdict(list)
    model.eval()
    for p in paths:
        b = gpu_batch(p)
        o = propose(model,box_head,b)
        base_hit = score_iou(o['base_box'],b['target'])>=.5
        cand_hit = (score_iou(o['local_box'],b['target'][:,None])>=.5)&o['usable']
        score = o['switch_logits'].sigmoid().masked_fill(~o['usable'],-1)
        quality, slot = score.max(1)
        best_hit = cand_hit.gather(1,slot[:,None])[:,0]
        boxes = o['local_box'][torch.arange(len(slot),device=slot.device),slot]
        for k,v in dict(base=base_hit,any_hit=cand_hit.any(1),quality=quality,best_hit=best_hit,
                        row=b['row'],image=b['image_id'],base_box=b['base'],best_box=boxes).items():
            fields[k].append(v.cpu())
    return {k:torch.cat(v) for k,v in fields.items()}


def describe(predictions,threshold):
    base = predictions['base']
    switched = predictions['quality']>=threshold
    selected = torch.where(switched,predictions['best_hit'],base)
    n = len(base)
    state = dict(n=n,base_hits=int(base.sum()),hits=int(selected.sum()),
                 rescued=int((selected&~base).sum()),damaged=int((~selected&base).sum()),
                 switched=int(switched.sum()),oracle_extra=int((predictions['any_hit']&~base).sum()))
    state['acc50'] = 100*state['hits']/n
    state['delta_pp'] = 100*(state['rescued']-state['damaged'])/n
    return state


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--smoke',action='store_true')
    cli = p.parse_args()
    assert __debug__ and torch.cuda.is_available()
    torch.set_num_threads(4)
    torch.manual_seed(SEED)
    order = random.Random(SEED)
    records = json.loads(gzip.decompress((ROOT/'records.json.gz').read_bytes()))
    expectation = json.loads((ROOT/'pilot_splits.json').read_bytes())['validation_baseline']
    out = ROOT/('smoke106' if cli.smoke else 'result106')
    out.mkdir(exist_ok=False)
    encoder = Encoder()
    names = ['train','calibration',*VALIDATION]
    batch_size = 16 if cli.smoke else 32
    train_records = {k:records[k][:32] if cli.smoke else records[k] for k in names}
    paths = {k:make_cache(encoder,train_records[k],k,batch_size,out/'cache',cli.smoke) for k in names}
    box_head = encoder.net.bbox_embed
    model = InstanceReadout(768,count=COUNT).cuda()
    opt = torch.optim.AdamW(model.parameters(),lr=3e-4)
    for ep in range(1,2 if cli.smoke else 5):
        model.train()
        order.shuffle(paths['train'])
        running = []
        nonzero = False
        for path in paths['train']:
            b = gpu_batch(path)
            result = propose(model,box_head,b,True)
            loss = readout_loss(result,b['target'],b['masks'],b['referred'],b['center_targets'],
                                b['valid'],strict_iou_weight=0.)
            predicted = propose(model,box_head,b)
            total = loss['center']+loss['mask']+loss['box']+selector_loss(predicted,b['target'])
            assert torch.isfinite(total)
            opt.zero_grad(set_to_none=True)
            total.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            nonzero |= bool(norm>.0)
            opt.step()
            running.append(total.detach().item())
        assert nonzero
        print('TRAIN',ep,round(sum(running)/len(running),5),flush=True)
    cal = evaluate(model,box_head,paths['calibration'])
    sweep = (.50,.55,.60,.65,.70,.75,.80,.85,.90,1.01)
    gate = max(sweep,key=lambda v:(describe(cal,v)['hits'],v))
    torch.save(dict(model=model.state_dict(),threshold=gate,seed=SEED,epochs=ep),out/'head.pt')
    summary = dict(seed=SEED,epochs=ep,threshold=gate,calibration=describe(cal,gate),val={})
    for k in VALIDATION:
        detail = evaluate(model,box_head,paths[k])
        torch.save(detail,out/f'{k}.pt')
        assert detail['row'].tolist()==[a['row'] for a in train_records[k]]
        summary['val'][k] = dict(gated=describe(detail,gate),top=describe(detail,0.))
        score = summary['val'][k]['gated']
        if not cli.smoke:
            assert (score['base_hits'],score['n'])==(expectation[k]['hits'],expectation[k]['n']),score
        print('RESULT',k,summary['val'][k],flush=True)
    tmp = out/'summary.json.part'
    tmp.write_text(json.dumps(summary,indent=2)+'\n')
    tmp.replace(out/'summary.json')
    print('PILOT106_DONE',flush=True)


if __name__=='__main__':
    main()
