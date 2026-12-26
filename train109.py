"""Train the transplanted AQSM in front of the OneRef single-box head."""
import argparse
import copy
import gzip
import hashlib
import json
import sys
import time
from pathlib import Path

import torch

from bridge109 import OneRefAQSM

GRID = (24,24)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('runtime',type=Path,help='Prepared 107 runtime with official OneRef and locked data')
    parser.add_argument('instancevg',type=Path,help='Official InstanceVG-B REC checkpoint')
    parser.add_argument('output',type=Path)
    parser.add_argument('--smoke',action='store_true')
    args = parser.parse_args()
    runtime = args.runtime.resolve()
    sys.path.insert(0,str(runtime))
    from train107 import FrozenOneRef, VAL, batches, box_loss, pixel_iou

    torch.manual_seed(10901)
    torch.set_num_threads(2)
    assert torch.cuda.is_available()
    torch.cuda.set_device(0)
    raw = (runtime/'records.json.gz').read_bytes()
    lock = json.loads((runtime/'split_lock.json').read_text())
    assert hashlib.sha256(raw).hexdigest()==lock['records_sha256']
    data = json.loads(gzip.decompress(raw))
    assert [r['row'] for r in data['train']]==lock['rows_train']
    assert all([r['row'] for r in data[s]]==lock['val'][s] for s in VAL)
    encoder = FrozenOneRef()
    capture = {}

    def record(module,inputs,output):
        capture['tokens'] = output['encoder_out']

    encoder.net.beit3.register_forward_hook(record)
    head = OneRefAQSM(copy.deepcopy(encoder.net.bbox_embed).requires_grad_(True))
    print('TRANSPLANT',head.load_transplant(args.instancevg),flush=True)
    head.cuda()

    def forward(batch):
        projected,prior,native,*_ = encoder(batch)
        tokens = capture.pop('tokens')
        valid = batch['valid'].cuda()
        result = head(tokens[:,1:577].float(),tokens[:,577:].float(),encoder.padding,
                      valid,projected,prior,GRID)
        return result,native

    with torch.no_grad():
        start = next(iter(batches(data[VAL[0]][:32],encoder)))
        head.eval()
        result, native = forward(start)
        torch.testing.assert_close(result['box'],native,atol=2e-6,rtol=1e-5)
    print('NATIVE_BOX_PARITY_OK',len(native),flush=True)

    args.output.mkdir()
    training = data['train'][:128] if args.smoke else data['train']
    peers = {r['row']:r for r in data['train']}
    optimizer = torch.optim.AdamW([
        dict(params=head.query_generation.parameters(),lr=3e-5),
        dict(params=list(head.img_embedding.parameters())+list(head.lan_embedding.parameters()),lr=3e-5),
        dict(params=[head.attention_gain,*head.query_readout.parameters()],lr=2e-4),
        dict(params=head.box_head.parameters(),lr=1e-5),
    ],weight_decay=.01)
    log = []
    origin = time.monotonic()
    for epoch in range(1,(1 if args.smoke else 4)+1):
        head.train()
        loader = batches(training,encoder,epoch-1,peers)
        for step,batch in enumerate(loader,1):
            result,_ = forward(batch)
            valid = batch['valid'].cuda()
            positive = batch['positive'].cuda()*valid
            visible = positive.sum(1)
            attention_loss = -(positive*result['attention'].clamp_min(1e-6).log()).sum(1)
            attention_loss = (attention_loss/visible.clamp_min(1e-6)).sum()/(visible>0).sum().clamp_min(1)
            loss = box_loss(result['box'],batch['target'].cuda())+.12*attention_loss
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(),1,error_if_nonfinite=True)
            if step==2 and epoch==1:
                assert any(p.grad is not None and torch.count_nonzero(p.grad) for p in head.query_generation.parameters())
                print('AQSM_GRADIENT_OK',flush=True)
            optimizer.step()
            if step in (1,5,len(loader)) or step%100==0:
                print('TRAIN',epoch,step,len(loader),round(float(loss.detach()),4),
                      round(time.monotonic()-origin,1),flush=True)
        metrics = {}
        head.eval()
        with torch.no_grad():
            for key in VAL:
                samples = data[key][:32] if args.smoke else data[key]
                eval_rows = []
                for batch in batches(samples,encoder):
                    result,_ = forward(batch)
                    box = result['box'].cpu()
                    native_score = pixel_iou(batch['reference'],batch['wh'],batch['pixel_gt'])
                    score = pixel_iou(box,batch['wh'],batch['pixel_gt'])
                    eval_rows.append(dict(box=box,base=native_score>=.50,new=score>=.50,
                                          row=batch['row'],point=result['point'].cpu()))
                report = {k:torch.cat([block[k] for block in eval_rows]) for k in eval_rows[0]}
                assert report['row'].tolist()==[r['row'] for r in samples]
                base,new = report['base'],report['new']
                metrics[key] = dict(n=len(base),base=int(base.sum()),new=int(new.sum()),
                                    rescued=int((new&~base).sum()),damaged=int((base&~new).sum()))
                torch.save(report,args.output/f'e{epoch}_{key}.pt')
        torch.save(dict(model=head.state_dict(),epoch=epoch,records_sha256=lock['records_sha256']),
                   args.output/f'epoch{epoch}.pt')
        log.append(dict(epoch=epoch,val=metrics))
        (args.output/'history.json').write_text(json.dumps(log,indent=2))
        print('VAL',epoch,json.dumps(metrics),flush=True)


if __name__=='__main__':
    main()
