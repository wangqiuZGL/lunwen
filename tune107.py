"""Continue 107 with two trainable OneRef encoder blocks."""
import argparse
import gzip
import hashlib
import json
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torchvision.ops import generalized_box_iou_loss

from train107 import ROOT, SEED, VAL, FrozenOneRef, Full107, batches, loss_terms, validate
from pilot106 import Samples, corners, score_iou

TAIL = 2
LAST_EPOCH = 12
RATES = (2e-4,8e-6,3e-6)


def load_records():
    source = (ROOT/'records.json.gz').read_bytes()
    lock = json.loads((ROOT/'split_lock.json').read_bytes())
    digest = hashlib.sha256(source).hexdigest()
    assert digest==lock['records_sha256']
    return json.loads(gzip.decompress(source)),digest


def teacher(data,digest):
    net = FrozenOneRef()
    batches = torch.utils.data.DataLoader(Samples(data['train'],net.transforms,False),
                                         batch_size=48,num_workers=8,pin_memory=True)
    file = ROOT/'teacher107.pt'
    assert not file.exists()
    rows,boxes,hits = [],[],[]
    for i,b in enumerate(batches,1):
        output = net(b)[2].cpu()
        rows.append(b['row'])
        boxes.append(output)
        hits.append(score_iou(output,b['target'])>=.5)
        if i%100==0 or i==len(batches):
            print('TEACHER',i,len(batches),flush=True)
    rows = torch.cat(rows)
    boxes = torch.cat(boxes)
    hits = torch.cat(hits)
    assert rows.tolist()==[r['row'] for r in data['train']]
    torch.save(dict(rows=rows,boxes=boxes,digest=digest),file.with_suffix('.part'))
    file.with_suffix('.part').replace(file)
    print('TEACHER_READY',len(rows),'misses',int((~hits).sum()),flush=True)


class TunableOneRef(FrozenOneRef):
    def __init__(self):
        super().__init__()
        self.tail = self.net.beit3.encoder.layers[-TAIL:]
        self.tail.requires_grad_(True)
        for name in ('visu_proj','vision_head','language_head'):
            module = getattr(self.net,name)
            assert len(module._forward_hooks)==1
            module._forward_hooks.clear()

            def record(module,args,output,key=name):
                self.activations[key] = output

            module.register_forward_hook(record)

    def __call__(self,batch):
        self.activations.clear()
        native = self.net(batch['image'].cuda(),batch['pad'].cuda(),batch['text'])[0]
        patch = self.activations['visu_proj'][:,1:].float()
        visual = F.normalize(self.activations['vision_head'][:,1:].float(),dim=-1)
        words = F.normalize(self.activations['language_head'].float(),dim=-1)
        prior = (visual*words[:,:1]).sum(-1)
        length = (~self.padding.bool()).sum(1,keepdim=True)
        position = torch.arange(words.size(1),device=words.device)[None,:]
        return patch,prior,native.float(),visual,words,(position>0)&(position<length-1)


def initialize(digest, resume=None):
    initial = torch.load(ROOT/'run107/epoch4.pt',weights_only=True,map_location='cpu')
    assert initial['records_sha256']==digest and initial['epoch']==4
    encoder = TunableOneRef()
    model = Full107(encoder.net.bbox_embed).cuda()
    model.load_state_dict(initial['weights'],strict=True)
    optimizer = torch.optim.AdamW([
        dict(params=[p for n,p in model.named_parameters() if not n.startswith('box_head.')]),
        dict(params=model.box_head.parameters()),
    ],weight_decay=.01)
    optimizer.load_state_dict(initial['optimizer'])
    optimizer.add_param_group(dict(params=encoder.tail.parameters(),lr=RATES[2]))
    if resume is not None:
        assert resume['records_sha256']==digest
        encoder.tail.load_state_dict(resume['tail'],strict=True)
        model.load_state_dict(resume['weights'],strict=True)
        optimizer.load_state_dict(resume['optimizer'])
    return encoder,model,optimizer


def fit_batch(encoder,model,optimizer,batch,amp,reference=None):
    with amp:
        features = encoder(batch)
    valid = batch['valid'].cuda()
    outputs = model(features,batch['wh'].cuda(),valid)
    native = features[2].detach() if reference is None else reference[batch['row'].cuda()]
    terms,pairs = loss_terms(outputs,batch,native,valid)
    target = batch['target'].cuda()
    missed = score_iou(native,target)<.5
    giou = generalized_box_iou_loss(corners(outputs[1]),corners(target),reduction='none')
    terms['native_misses'] = .20*(giou*missed).sum()/missed.sum().clamp_min(1)
    optimizer.zero_grad(set_to_none=True)
    loss = sum(terms.values())
    loss.backward()
    params = [p for group in optimizer.param_groups for p in group['params']]
    torch.nn.utils.clip_grad_norm_(params,1,error_if_nonfinite=True)
    optimizer.step()
    return float(loss.detach()),pairs,int(missed.sum())


def probe(data,digest,batch,amp):
    encoder,model,optimizer = initialize(digest)
    for group,rate in zip(optimizer.param_groups,RATES):
        group['lr'] = rate
    train = sorted(data['train'],key=lambda r:len(r['expressions'][r['q']]),reverse=True)[:2*batch]
    peers = {r['row']:r for r in data['train']}
    start = time.monotonic()
    for b in batches(train,encoder,0,peers,size=batch):
        fit_batch(encoder,model,optimizer,b,amp)
    torch.cuda.synchronize()
    total = torch.cuda.get_device_properties(0).total_memory
    active = torch.cuda.max_memory_allocated()
    reserved = torch.cuda.max_memory_reserved()
    result = dict(batch=batch,active_mib=round(active/2**20),
                  reserved_mib=round(reserved/2**20),total_mib=round(total/2**20),
                  percent=100*reserved/total,seconds=round(time.monotonic()-start,1))
    print('MEMORY_PROBE',json.dumps(result),flush=True)
    (ROOT/f'probe107_{batch}.json').write_text(json.dumps(result))


def fit(data,digest,batch,amp):
    path = ROOT/'tune107'
    path.mkdir(exist_ok=True)
    history_path = path/'history.json'
    history = json.loads((history_path if history_path.exists() else ROOT/'run107/history.json').read_text())
    assert len(history)>=4
    last = history[-1]['epoch']
    resume = (torch.load(path/f'epoch{last}.pt',weights_only=True,map_location='cpu') if last>4 else None)
    encoder,model,optimizer = initialize(digest,resume)
    saved = torch.load(ROOT/'teacher107.pt',weights_only=True,map_location='cpu')
    assert saved['digest']==digest and saved['rows'].tolist()==[r['row'] for r in data['train']]
    reference = torch.full((int(saved['rows'].max())+1,4),float('nan'),device='cuda')
    reference[saved['rows'].cuda()] = saved['boxes'].cuda()
    peers = {r['row']:r for r in data['train']}
    original = ROOT/'run107'
    start = time.monotonic()
    print('TUNE_START',last+1,batch,'trainable_backbone',sum(p.numel() for p in encoder.tail.parameters()),flush=True)
    for epoch in range(last+1,LAST_EPOCH+1):
        model.train()
        train = batches(data['train'],encoder,0,peers,size=batch)
        train.generator.manual_seed(SEED+epoch)
        n_pairs,n_misses = 0,0
        for step,b in enumerate(train,1):
            position = (epoch-5)*len(train)+step-1
            warm = min(1,(position+1)/80)
            decay = .2+.8*(1+math.cos(math.pi*position/(8*len(train))))/2
            for group,rate in zip(optimizer.param_groups,RATES):
                group['lr'] = rate*(.2+.8*warm)*decay
            loss,pairs,misses = fit_batch(encoder,model,optimizer,b,amp,reference)
            n_pairs += pairs
            n_misses += misses
            if step==2 and epoch==5:
                assert any(p.grad is not None and p.grad.abs().max()>0 for p in encoder.tail.parameters())
            if step in (1,5,len(train)) or step%50==0:
                print('TUNE',epoch,step,len(train),round(loss,4),
                      n_pairs,n_misses,'seconds',round(time.monotonic()-start,1),
                      'peak-reserved-MiB',round(torch.cuda.max_memory_reserved()/2**20),flush=True)
        results = {}
        for split in VAL:
            report,prediction = validate(encoder,model,data[split])
            torch.save(prediction,path/f'e{epoch}_{split}.pt')
            results[split] = report
            print('VAL',epoch,split,json.dumps(report),flush=True)
        history.append(dict(epoch=epoch,hard_pairs=n_pairs,native_train_misses=n_misses,val=results))
        state = dict(weights=model.state_dict(),tail=encoder.tail.state_dict(),
                     optimizer=optimizer.state_dict(),epoch=epoch,records_sha256=digest)
        torch.save(state,path/f'epoch{epoch}.part')
        (path/f'epoch{epoch}.part').replace(path/f'epoch{epoch}.pt')
        tmp = path/'history.part'
        tmp.write_text(json.dumps(history,indent=2))
        tmp.replace(history_path)
    best = max(history,key=lambda e: sum(r['exp107']/r['n'] for r in e['val'].values()))
    best_epoch = best['epoch']
    checkpoint = (original if best_epoch<=4 else path)/f'epoch{best_epoch}.pt'
    frozen = dict(epoch=best_epoch,weights=str(checkpoint),sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest())
    (path/'selected.json').write_text(json.dumps(frozen,indent=2))
    print('TUNE_DONE',json.dumps(frozen),flush=True)


def main():
    p = argparse.ArgumentParser()
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument('--teacher',action='store_true')
    mode.add_argument('--probe',type=int)
    mode.add_argument('--batch',type=int)
    args = p.parse_args()
    torch.set_num_threads(2)
    torch.cuda.set_device(0)
    amp = torch.autocast('cuda',dtype=torch.bfloat16)
    torch.manual_seed(SEED)
    data,digest = load_records()
    if args.teacher:
        teacher(data,digest)
    elif args.probe:
        probe(data,digest,args.probe,amp)
    else:
        fit(data,digest,args.batch,amp)


if __name__ == '__main__':
    main()
