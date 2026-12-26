"""Full SSC, token evidence, same-class discrimination and FESR pilot."""
import argparse
import copy
import gzip
import hashlib
import json
import math
import time
from os import environ
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn
from torchvision.ops import generalized_box_iou_loss

selected_gpu = environ.get('CUDA_VISIBLE_DEVICES')
from pilot106 import Encoder, Samples, corners, read_mask, score_iou
# The pinned upstream eval module sets CUDA_VISIBLE_DEVICES during import.
if selected_gpu is None:
    environ.pop('CUDA_VISIBLE_DEVICES',None)
else:
    environ['CUDA_VISIBLE_DEVICES'] = selected_gpu
from auxiliary_interface78 import AuxiliaryInterface78
from edge84 import Edge84, sample as edge_profiles

ROOT = Path(__file__).resolve().parent
VAL = ('val_refcoco_unc','val_refcocoplus_unc','val_refcocog_umd')
SEED, BATCH, EPOCHS = 10701, 32, 4


class MixedSamples(Samples):
    def __init__(self, rows, transform, epoch=None, peer_masks=None):
        super().__init__(rows,transform,False)
        self.epoch = epoch
        self.peer_masks = peer_masks

    def __getitem__(self, index):
        row = self.rows[index]
        out = super().__getitem__(index)
        out['wh'] = torch.tensor([row['width'],row['height']])
        if self.epoch is not None:
            q = (row['q']+self.epoch) % len(row['expressions'])
            out['text'] = row['expressions'][q].lower()
            out['positive'] = read_mask(row)
            peer = self.peer_masks.get(row['negative'])
            out['negative'] = read_mask(peer) if peer is not None else torch.zeros_like(out['positive'])
        else:
            out['old105'] = torch.tensor(row['old105'])
            out['pixel_gt'] = torch.tensor(row['bbox'],dtype=torch.float64)
        return out


class FrozenOneRef(Encoder):
    def __init__(self):
        super().__init__()

        def token_padding(module, args, kwargs):
            self.padding = kwargs['text_padding_position']

        self.net.beit3.register_forward_pre_hook(token_padding,with_kwargs=True)

    def __call__(self,batch):
        patch, prior, native = super().__call__(batch)
        visual = F.normalize(self.activations['vision_head'][:,1:],dim=-1)
        words = F.normalize(self.activations['language_head'],dim=-1)
        length = (~self.padding.bool()).sum(1,keepdim=True)
        position = torch.arange(words.size(1),device=words.device)[None,:]
        word_mask = (position>0)&(position<length-1)
        return patch,prior,native,visual,words,word_mask


class Full107(nn.Module):
    def __init__(self, native_box_head):
        super().__init__()
        self.patch_proj = nn.Linear(768,64,bias=False)
        self.word_proj = nn.Linear(768,64,bias=False)
        self.word_gate = nn.Linear(768,1,bias=False)
        self.gain = nn.Parameter(torch.zeros(()))
        self.ssc = AuxiliaryInterface78('S')
        self.ssc.set_full_stage(True)
        self.box_head = copy.deepcopy(native_box_head).requires_grad_(True)
        self.edge = Edge84()

    def forward(self, features, wh, valid):
        patch,prior,_,visual,words,word_mask = features
        query = F.normalize(self.patch_proj(visual),dim=-1)
        key = F.normalize(self.word_proj(words),dim=-1)
        word_score = self.word_gate(words).squeeze(-1).masked_fill(~word_mask,-1e4)
        agree = (4*(query@key.transpose(-2,-1))+word_score.log_softmax(-1)[:,None,:]).logsumexp(-1)/4
        response = prior + 0.75*self.gain.tanh()*agree*valid
        pooled = (patch*self.ssc.pool_weights(response)[...,None]).sum(1)
        coarse = self.box_head(pooled).sigmoid()
        profiles = edge_profiles(coarse,wh,response,self.ssc.positive_scale(),self.ssc.bias)
        refined = self.edge(profiles,coarse)
        return coarse,refined,self.ssc.mask_logits(response)


def box_loss(box,target):
    giou = generalized_box_iou_loss(corners(box),corners(target),reduction='mean')
    return 5*F.l1_loss(box,target)+2*giou


def loss_terms(outputs, batch, native, valid):
    coarse,refined,logits = outputs
    target = batch['target'].cuda()
    positive = batch['positive'].cuda()*valid
    negative = batch['negative'].cuda()*valid
    area = valid.sum().clamp_min(1)
    region = (F.binary_cross_entropy_with_logits(logits,positive,reduction='none')*valid).sum()/area
    p = logits.sigmoid()*valid
    dice = 1-((2*(p*positive).sum(1)+1)/(p.sum(1)+positive.sum(1)+1)).mean()
    pos_only,neg_only = (positive-negative).relu(),(negative-positive).relu()
    npos,nneg = pos_only.sum(1),neg_only.sum(1)
    pair = (npos>0.25)&(nneg>0.25)
    pos_response = (logits*pos_only).sum(1)/npos.clamp_min(0.25)
    neg_response = (logits*neg_only).sum(1)/nneg.clamp_min(0.25)
    hard = (F.softplus(0.15+neg_response-pos_response)*pair).sum()/pair.sum().clamp_min(1)
    reliable = score_iou(native,target)>=0.70
    retain = ((refined-native).abs().mean(1)*reliable).sum()/reliable.sum().clamp_min(1)
    return dict(box=.35*box_loss(coarse,target)+.65*box_loss(refined,target),
                ssc=.12*region+.12*dice,hard=.20*hard,retain=2*retain),int(pair.sum())


def pixel_iou(box,wh,bbox):
    """Shared raw-image clipping for native, 105, and 107."""
    wh = wh.double()
    long_side = wh.amax(1,keepdim=True)
    resized = (384*wh/long_side).round()
    origin = ((384-resized)//2).repeat(1,2)
    cap = (wh-1).repeat(1,2)
    pred = torch.minimum((corners(box.double())*384-origin).clamp_min(0)/(resized/wh).repeat(1,2),cap)
    truth = torch.cat((bbox[:,:2],bbox[:,:2]+bbox[:,2:]),1)
    truth = torch.minimum(truth.clamp_min(0),cap)
    inter = (torch.minimum(pred[:,2:],truth[:,2:])-torch.maximum(pred[:,:2],truth[:,:2])).clamp_min(0).prod(1)
    union = (pred[:,2:]-pred[:,:2]).prod(1)+(truth[:,2:]-truth[:,:2]).prod(1)-inter
    return inter/union.clamp_min(1e-8)


def batches(rows, encoder, epoch=None, peers=None, size=BATCH):
    return torch.utils.data.DataLoader(
        MixedSamples(rows,encoder.transforms,epoch,peers),
        batch_size=size, shuffle=epoch is not None, num_workers=8, pin_memory=True,
        generator=torch.Generator().manual_seed(SEED+(epoch or 0)))


@torch.no_grad()
def validate(encoder,model,rows,initial=False):
    items = []
    model.eval()
    for b in batches(rows,encoder):
        features = encoder(b)
        wh = b['wh'].cuda()
        prediction = model(features,wh,b['valid'].cuda())[1]
        if initial:
            torch.testing.assert_close(prediction,features[2],atol=2e-6,rtol=1e-5)
        refs = (b['reference'],b['old105'],prediction.cpu())
        score = torch.stack([pixel_iou(box,b['wh'],b['pixel_gt']) for box in refs],1)
        items.append(dict(row=b['row'],image=b['image_id'],iou=score,box=prediction.cpu()))
    pack = {key:torch.cat([item[key] for item in items]) for key in items[0]}
    one,old,new = (pack['iou']>=.5).unbind(1)
    assert pack['row'].unique().numel()==len(one)
    report = dict(n=len(one),native=int(one.sum()),old105=int(old.sum()),exp107=int(new.sum()),
                  rescued=int((new&~one).sum()),damaged=int((one&~new).sum()))
    return report,pack


def main():
    p = argparse.ArgumentParser()
    modes = p.add_mutually_exclusive_group()
    modes.add_argument('--check',action='store_true')
    modes.add_argument('--smoke',action='store_true')
    args = p.parse_args()
    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    records = (ROOT/'records.json.gz').read_bytes()
    lock = json.loads((ROOT/'split_lock.json').read_bytes())
    assert hashlib.sha256(records).hexdigest()==lock['records_sha256']
    data = json.loads(gzip.decompress(records))
    assert [r['row'] for r in data['train']]==lock['rows_train']
    assert all([r['row'] for r in data[s]]==lock['val'][s] for s in VAL)
    encoder = FrozenOneRef()
    model = Full107(encoder.net.bbox_embed).cuda()
    init,_ = validate(encoder,model,data[VAL[0]][:32],initial=True)
    assert init['native']==init['exp107']
    print('NATIVE_START_OK',init,flush=True)
    if args.check:
        return
    path = ROOT/('smoke107' if args.smoke else 'run107')
    path.mkdir()
    rates = (4e-4,1e-5)
    optimizer = torch.optim.AdamW([
        dict(params=[p for n,p in model.named_parameters() if not n.startswith('box_head.')],lr=rates[0]),
        dict(params=model.box_head.parameters(),lr=rates[1]),
    ],weight_decay=.01)
    train = data['train'][:128] if args.smoke else data['train']
    peers = {r['row']:r for r in data['train']}
    history = []
    start = time.monotonic()
    for epoch in range(1,(1 if args.smoke else EPOCHS)+1):
        model.train()
        pair_total = 0
        loaders = batches(train,encoder,epoch-1,peers)
        for step,batch in enumerate(loaders,1):
            t = (epoch-1+(step-1)/len(loaders))/EPOCHS
            weight = min(1,(step+len(loaders)*(epoch-1))/50)*(.20+.80*(1+math.cos(math.pi*t))/2)
            for group,rate in zip(optimizer.param_groups,rates):
                group['lr'] = rate*weight
            features = encoder(batch)
            valid = batch['valid'].cuda()
            out = model(features,batch['wh'].cuda(),valid)
            terms,pairs = loss_terms(out,batch,features[2],valid)
            optimizer.zero_grad(set_to_none=True)
            loss = sum(terms.values())
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1,error_if_nonfinite=True)
            if epoch==1 and step==2:
                for component in (model.patch_proj,model.word_proj,model.word_gate,model.ssc,
                                  model.box_head,model.edge):
                    assert any(p.grad is not None and p.grad.abs().max()>0 for p in component.parameters())
                assert model.gain.grad.abs()>0
                print('ALL_MODULE_GRADIENTS_OK',flush=True)
            optimizer.step()
            pair_total += pairs
            if step in (1,5) or step%50==0 or step==len(loaders):
                print('TRAIN',epoch,step,len(loaders),round(loss.item(),4),'pairs',pair_total,
                      'seconds',round(time.monotonic()-start,1),flush=True)
        assert pair_total>0
        results = {}
        for split in VAL:
            rows = data[split][:32] if args.smoke else data[split]
            report,prediction = validate(encoder,model,rows)
            torch.save(prediction,path/f'e{epoch}_{split}.pt')
            print('VAL',epoch,split,json.dumps(report),flush=True)
            results[split] = report
        history.append(dict(epoch=epoch,hard_pairs=pair_total,val=results))
        torch.save(dict(weights=model.state_dict(),optimizer=optimizer.state_dict(),
                        epoch=epoch,records_sha256=lock['records_sha256']),path/f'epoch{epoch}.pt')
        temporary = path/'history.json.part'
        temporary.write_text(json.dumps(history,indent=2))
        temporary.replace(path/'history.json')
    print('EXP107_DONE',round(time.monotonic()-start,1),flush=True)


if __name__ == '__main__':
    main()
