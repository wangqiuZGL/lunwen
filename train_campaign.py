"""Run both stages of the OneRef instance localization experiment."""
import argparse
import copy
import gzip
import hashlib
import json
import os
import random
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

import torch
import torch.nn.functional as F

from full_head110 import (
    FeatureBridge,configure_phase,decode_box_and_mask,original_target,score_stretched,
)

WEIGHT_SHA = '3e0a8a2e42505ec4c3c51b880ef3b0b9b5f4eb5fd8f74f3d04f324c7b3203c0b'
SPLIT = 'val_refcoco_unc'
BATCH = 16
EPOCHS = 6
TEST = ('testA_refcoco_unc','testB_refcoco_unc','testA_refcocoplus_unc',
        'testB_refcocoplus_unc','test_refcocog_umd')


def file_hash(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for part in iter(lambda:stream.read(2**20),b''):
            digest.update(part)
    return digest.hexdigest()


def paired_batches(rows,teacher_data,student_cls,transform,batch_size):
    student_data = torch.utils.data.DataLoader(
        student_cls(rows,transform,False),batch_size=batch_size,num_workers=6,shuffle=False)
    assert len(teacher_data)==len(student_data)
    for teacher,student in zip(teacher_data,student_data):
        yield teacher,student


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('oneref',type=Path)
    parser.add_argument('instance',type=Path)
    parser.add_argument('weights',type=Path)
    parser.add_argument('val_masks',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--mine',type=Path)
    parser.add_argument('--categories',type=Path)
    parser.add_argument('--records-root',type=Path)
    parser.add_argument('--seed',type=int,default=11001)
    parser.add_argument('--no-align',action='store_true')
    parser.add_argument('--negative-file',type=Path)
    parser.add_argument('--rank-weight',type=float,default=0.0)
    parser.add_argument('--quick-from',type=Path)
    parser.add_argument('--epoch-records',type=int)
    parser.add_argument('--warm-batch',type=int,default=BATCH)
    parser.add_argument('--joint-batch',type=int,default=BATCH)
    parser.add_argument('--probe-stage',type=int,choices=(1,3))
    args = parser.parse_args()
    source = args.oneref.resolve()
    official = args.instance.resolve()
    weights = args.weights.resolve()
    out = args.output.resolve()
    val_sidecar = json.loads(gzip.decompress(args.val_masks.read_bytes()))
    sys.path[:0] = [str(source),str(official)]
    from train107 import FrozenOneRef, VAL, box_loss
    from pilot106 import Samples
    from mmcv import Config
    from instancevg.datasets import build_dataset,build_dataloader
    from instancevg.datasets.pipelines.loading import clean_string
    from instancevg.datasets.utils import extract_data,tokenize
    from instancevg.models import build_model
    from pycocotools.mask import decode as decode_rle
    from pycocotools.mask import frPyObjects,merge
    import cv2
    import numpy as np

    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    assert torch.cuda.is_available()
    torch.cuda.set_device(0)
    records_root = args.records_root or source
    raw = (records_root/'records.json.gz').read_bytes()
    lock = json.loads((records_root/'split_lock.json').read_bytes())
    assert hashlib.sha256(raw).hexdigest()==lock['records_sha256']
    pack = json.loads(gzip.decompress(raw))
    assert [r['row'] for r in pack['train']]==lock['rows_train']
    assert all([r['row'] for r in pack[s]]==lock['val'][s] for s in VAL)
    training_by_id = {r['row']:r for r in pack['train']}
    rank_pairs = {}
    if args.negative_file:
        mining = json.loads(args.negative_file.read_bytes())
        assert mining['train_lock']==lock['records_sha256']
        rank_pairs = {int(k):r['negative'] for k,r in mining['selected'].items()}
        assert all(k in training_by_id and j in training_by_id for k,j in rank_pairs.items())
        assert all(training_by_id[k]['image_id']==training_by_id[j]['image_id'] for k,j in rank_pairs.items())
    if args.rank_weight>0:
        assert rank_pairs,'No verified wrong-instance masks'

    class StudentRows(Samples):
        use_rank = False

        def __getitem__(self,index):
            row = self.rows[index]
            data = super().__getitem__(index)
            data['wh'] = torch.tensor([row['width'],row['height']])
            data['pixel_gt'] = torch.tensor(row['bbox'],dtype=torch.float64)
            data['teacher_text'] = clean_string(row['expressions'][row['q']])
            if self.use_rank:
                negative = rank_pairs.get(row['row'])
                mask = np.zeros((80,80),dtype=np.uint8)
                if negative is not None:
                    negative_row = training_by_id[negative]
                    raw_mask = negative_row['mask']
                    h,w = negative_row['height'],negative_row['width']
                    if isinstance(raw_mask,list):
                        raw_mask = merge(frPyObjects(raw_mask,h,w))
                    elif isinstance(raw_mask['counts'],list):
                        raw_mask = frPyObjects(raw_mask,h,w)
                    mask = cv2.resize(decode_rle(raw_mask),(80,80),interpolation=cv2.INTER_NEAREST)
                data['wrong_mask'] = torch.from_numpy(mask)
            return data

    def loaders(rows,name,batch_size=BATCH):
        clean_rows = [dict(r,expressions=[r['expressions'][r['q']]]) for r in rows]
        folder = out/name
        folder.mkdir(exist_ok=True)
        ann = folder/'annotations.json'
        clean = {SPLIT:clean_rows}
        ann.write_text(json.dumps(clean,separators=(',',':')),encoding='utf-8')
        tokenize(str(ann),clean,None)
        context = copy.deepcopy(cfg.data[SPLIT])
        context.annsfile,context.imgsfile = str(ann),str(source/'images')
        context.word_emb_cfg = None
        dataset = build_dataset(context)
        assert len(dataset)==len(rows)
        cfg.data.samples_per_gpu = batch_size
        return dataset,build_dataloader(cfg,dataset)

    os.chdir(official)
    out.mkdir()
    cfg = Config.fromfile(str(official/'configs/refcoco/InstanceVG-B-refcoco/InstanceVG-B-refcoco.py'))
    cfg.distributed,cfg.rank,cfg.world_size = False,0,1
    cfg.data.samples_per_gpu,cfg.data.workers_per_gpu = BATCH,4
    cfg.model.vis_enc.pretrain = None
    cfg.model.process_visual = False
    cfg.model.mask_save_target_dir = str(out)
    training = pack['train']
    if args.smoke or args.quick_from:
        qty = 128 if args.smoke else 4096
        hard = [r for r in training if r['row'] in rank_pairs][:qty//2]
        remaining = [r for r in training if r['row'] not in rank_pairs]
        random.Random(args.seed).shuffle(remaining)
        training = hard+remaining[:qty-len(hard)]
    if args.probe_stage is not None:
        cap = (args.warm_batch if args.probe_stage==1 else args.joint_batch)*6
        training = list(training)
        random.Random(args.seed).shuffle(training)
        training = training[:cap]
    boot,_ = loaders(training[:BATCH],'bootstrap')
    assert file_hash(weights)==WEIGHT_SHA
    model = build_model(cfg.model,word_emb=boot.word_emb,num_token=boot.num_token)
    state = torch.load(weights,map_location='cpu',weights_only=False)['state_dict']
    model.load_state_dict({(k[7:] if k.startswith('module.') else k):v for k,v in state.items()},strict=True)
    del state
    model.eval().requires_grad_(False).cuda()
    original = FrozenOneRef()
    bridge = FeatureBridge().cuda()
    student_head = copy.deepcopy(model.head).eval()
    tail = original.net.beit3.encoder.layers[-2:]
    opt = torch.optim.AdamW([
        dict(params=bridge.parameters()),
        dict(params=student_head.parameters()),
        dict(params=tail.parameters()),
    ],weight_decay=.01)

    def inputs_for(inputs,student):
        t = extract_data(inputs)
        image,ids,pad = tuple(t[k] for k in ('img','ref_expr_inds','text_attention_mask'))
        assert image.shape[-2:]==(320,320) and ids.shape[1]==20
        assert len(t['img_metas'])==len(student['teacher_text'])
        for meta,text,ident in zip(t['img_metas'],student['teacher_text'],student['image_id'].tolist()):
            assert meta['expression']==text
            assert int(Path(meta['filename']).stem.rsplit('_',1)[-1])==ident
        return t,image,ids,pad

    def teacher_features(image,ids,pad):
        with torch.no_grad():
            teacher_v,teacher_t,teacher_cls = model.extract_visual_language(image,ids,pad)
            teacher_v = teacher_v.transpose(1,2).reshape(-1,768,20,20)
        return teacher_v,teacher_t,teacher_cls

    def student_features(student,ids,pad):
        tokens = original.net.beit3(
            textual_tokens=ids,visual_tokens=student['image'].cuda(),
            text_padding_position=pad)['encoder_out']
        vv = tokens[:,1:577].transpose(1,2).reshape(-1,768,24,24)
        return vv,tokens[:,577:]

    def batches_for(rows,name,rank=False,batch_size=BATCH):
        _,batch = loaders(rows,name,batch_size)
        rows_type = StudentRows
        if rank:
            class RankRows(StudentRows):
                use_rank = True
            rows_type = RankRows
        return paired_batches(rows,batch,rows_type,original.transforms,batch_size)

    with torch.no_grad():
        sample = next(batches_for(training[:BATCH],'parity'))
        _,image,ids,pad = inputs_for(*sample)
        tv,tt,cls = teacher_features(image,ids,pad)
        original_head,_ = model.head.forward_test(tv,cls,tt,pad,image)
        checked = decode_box_and_mask(model.head,tv,tt,pad)
        torch.testing.assert_close(checked['box'],original_head['pred_bbox'][:,0],atol=2e-6,rtol=1e-5)
        torch.testing.assert_close(checked['cls'],original_head['pred_class'],atol=2e-6,rtol=1e-5)
        masks = F.interpolate(checked['mask'][:,None],size=(320,320),mode='bilinear',align_corners=True)
        torch.testing.assert_close(masks,original_head['pred_mask'],atol=2e-5,rtol=1e-5)
    print('OFFICIAL_FULL_HEAD_PARITY_OK',len(image),flush=True)

    if args.mine:
        categories = json.loads(args.categories.read_bytes())
        snapshot = json.loads((args.mine.parent/'selected.json').read_bytes())
        assert file_hash(args.mine)==snapshot['checksum']
        saved = torch.load(args.mine,map_location='cpu',weights_only=True)
        assert saved['epoch']==snapshot['epoch'] and saved['train_lock']==snapshot['source_train']
        bridge.load_state_dict(saved['bridge'])
        student_head.load_state_dict(saved['head'])
        tail.load_state_dict(saved['tail'])
        bridge.eval()
        groups = defaultdict(dict)
        for r in training:
            group = groups[r['image_id'],categories[str(r['row'])]]
            group.setdefault(tuple(r['bbox']),r)
        candidates = [r for r in training if len(groups[r['image_id'],categories[str(r['row'])]])>1]
        selected = {}
        severe = 0
        count = 0
        with torch.no_grad():
            for teacher,student in batches_for(candidates,'paired_mine'):
                _,_,ids,pad = inputs_for(teacher,student)
                wh = student['wh'].cuda()
                v,w = bridge(*student_features(student,ids,pad),wh)
                box = decode_box_and_mask(student_head,v,w,pad)['box']
                match_truth = score_stretched(box,student['pixel_gt'].cuda(),wh).cpu()
                rows = candidates[count:count+len(box)]
                assert student['row'].tolist()==[r['row'] for r in rows]
                for i,(r,score) in enumerate(zip(rows,match_truth.tolist())):
                    if score>=.50:
                        continue
                    alternatives = [n for b,n in groups[r['image_id'],categories[str(r['row'])]].items()
                                    if b!=tuple(r['bbox']) and n['mask']]
                    if not alternatives:
                        continue
                    size = wh[i:i+1].expand(len(alternatives),-1)
                    other = torch.tensor([n['bbox'] for n in alternatives],device=wh.device)
                    matches = score_stretched(box[i:i+1].expand(len(alternatives),-1),other,size)
                    truth = original_target(student['pixel_gt'][i:i+1].cuda(),wh[i:i+1])
                    a,b = truth.chunk(2,1)
                    normalized = torch.cat(((a+b)/2/wh[i:i+1],(b-a)/wh[i:i+1]),1)
                    overlaps = score_stretched(normalized.expand(len(alternatives),-1),other,size)
                    matches = matches.masked_fill(overlaps>.10,-1)
                    best = int(matches.argmax())
                    hit = float(matches[best])
                    if hit>=.50:
                        selected[str(r['row'])] = dict(negative=alternatives[best]['row'],
                                                      original_iou=score,negative_iou=hit)
                        severe += score<.30
                count += len(rows)
                if count%3200==0 or count==len(candidates):
                    print('MINE_PROGRESS',count,len(candidates),len(selected),severe,flush=True)
        assert count==len(candidates)
        result = dict(train_lock=lock['records_sha256'],checkpoint=snapshot['checksum'],
                      rows=len(training),scored=count,severe=severe,selected=selected)
        (out/'negatives.json').write_text(json.dumps(result,indent=2))
        print('MINE_COMPLETE',len(training),count,len(selected),severe,flush=True)
        return

    def eval_rows(rows,name,epoch,capture=False):
        ready = [dict(r,mask=val_sidecar[name][str(r['row'])]) for r in rows]
        preds,labels = [],[]
        with torch.no_grad():
            for teacher,student in batches_for(ready,f'eval_{name}'):
                _,_,ids,pad = inputs_for(teacher,student)
                v,w = student_features(student,ids,pad)
                wh = student['wh'].cuda()
                v,w = bridge(v,w,wh)
                pred = decode_box_and_mask(student_head,v,w,pad)['box']
                labels.append(student['row'])
                preds.append(score_stretched(pred,student['pixel_gt'].cuda(),wh).cpu())
        indexes,score = torch.cat(labels),torch.cat(preds)
        assert indexes.tolist()==[r['row'] for r in rows]
        previous = torch.load(source/'official107'/f'{name}.pt',map_location='cpu',weights_only=True)
        assert torch.equal(previous['row'][indexes],indexes)
        assert previous['image'][indexes].tolist()==[r['image_id'] for r in rows]
        old = previous['iou'][indexes,2]
        new_hit,old_hit = score>=.50,old>=.50
        result = dict(n=len(old),exp107=int(old_hit.sum()),exp110=int(new_hit.sum()),
                      rescued=int((new_hit&~old_hit).sum()),damaged=int((~new_hit&old_hit).sum()),
                      severe_rescued=int((new_hit&(old<.30)).sum()))
        if capture:
            torch.save(dict(row=indexes,exp110_iou=score,exp107_iou=old),out/f'e{epoch}_{name}.pt')
        return result

    if args.quick_from:
        warm = torch.load(args.quick_from,map_location='cpu',weights_only=True)
        assert warm['epoch']==2 and warm['train_lock']==lock['records_sha256']
        bridge.load_state_dict(warm['bridge'])
        student_head.load_state_dict(warm['head'])
        tail.load_state_dict(warm['tail'])
    schedule = ((args.probe_stage,) if args.probe_stage is not None else
                (3,) if args.quick_from else range(1,(3 if args.smoke else EPOCHS)+1))
    history = []
    coverage = 0
    for epoch in schedule:
        alignment_weight = configure_phase(original.net.beit3,student_head,opt,epoch)
        if args.no_align:
            alignment_weight = 0.
        bridge.train()
        order = list(training)
        if args.epoch_records:
            assert 0<args.epoch_records<=len(order)
            random.Random(args.seed).shuffle(order)
            offset = (epoch-1)*args.epoch_records%len(order)
            order = (order+order)[offset:offset+args.epoch_records]
        random.Random(args.seed+epoch).shuffle(order)
        use_rank = args.rank_weight>0 and epoch>2
        n_ranked = 0
        batch_size = args.warm_batch if epoch<=2 else args.joint_batch
        times = []
        after_first = None
        for step,(teacher,student) in enumerate(batches_for(order,'train',rank=use_rank,batch_size=batch_size),1):
            if args.probe_stage is not None:
                torch.cuda.synchronize()
                started = time.monotonic()
            data,img,ids,pad = inputs_for(teacher,student)
            v,w = student_features(student,ids,pad)
            wh = student['wh'].cuda()
            v,w = bridge(v,w,wh)
            output = decode_box_and_mask(student_head,v,w,pad)
            xyxy = original_target(student['pixel_gt'].cuda().float(),wh)
            tl,br = xyxy.chunk(2,dim=1)
            target = torch.cat(((tl+br)/2/wh,(br-tl)/wh),1)
            decoded = np.stack([decode_rle(m) for m in data['gt_mask_rle']])
            assert decoded.shape==(len(wh),320,320)
            region = torch.from_numpy(decoded).cuda().float()
            region = F.interpolate(region[:,None],size=output['mask'].shape[-2:],mode='area')[:,0]
            if alignment_weight:
                tv,tt,_ = teacher_features(img,ids,pad)
                alignment = F.smooth_l1_loss(v,tv)+F.smooth_l1_loss(w[~pad.bool()],tt[~pad.bool()])
            else:
                alignment = 0.
            masks = output['mask'].sigmoid().flatten(1)
            pixels = region.flatten(1)
            dice = 1-((2*(masks*pixels).sum(1)+1)/(masks.sum(1)+pixels.sum(1)+1)).mean()
            loss = (box_loss(output['box'],target)+.4*F.binary_cross_entropy_with_logits(output['mask'],region)
                    +.4*dice+alignment_weight*alignment)
            if use_rank:
                wrong = F.interpolate(student['wrong_mask'][:,None].cuda().float(),
                                      size=output['mask'].shape[-2:],mode='area')[:,0]
                pos = (region-wrong).relu().flatten(1)
                neg = (wrong-region).relu().flatten(1)
                pa,na = pos.sum(1),neg.sum(1)
                usable = (pa>1)&(na>1)
                evidence = output['mask'].flatten(1)
                positive_logit = (evidence*pos).sum(1)/pa.clamp_min(1)
                negative_logit = (evidence*neg).sum(1)/na.clamp_min(1)
                rank_loss = (F.softplus(.15+negative_logit-positive_logit)*usable).sum()/usable.sum().clamp_min(1)
                loss = loss+args.rank_weight*rank_loss
                n_ranked += int(usable.sum())
            opt.zero_grad(set_to_none=True)
            loss.backward()
            params = [p for group in opt.param_groups for p in group['params'] if p.requires_grad]
            norm = torch.nn.utils.clip_grad_norm_(params,1,error_if_nonfinite=True)
            if step==1:
                assert norm>0
                if epoch==3:
                    for part in (student_head,tail):
                        assert any(p.grad is not None and p.grad.abs().max()>0 for p in part.parameters())
                    print('JOINT_GRADIENT_OK',flush=True)
            opt.step()
            if args.probe_stage is not None:
                torch.cuda.synchronize()
                times.append(time.monotonic()-started)
                if after_first is None:
                    after_first = time.monotonic()
            if step==1 or step%50==0:
                print('TRAIN',epoch,step,round(float(loss.detach()),4),'ranked',n_ranked,flush=True)
        if args.probe_stage is not None:
            elapsed = time.monotonic()-after_first
            memory = subprocess.check_output(['nvidia-smi','-i','0','--query-gpu=memory.used,memory.total',
                                              '--format=csv,noheader,nounits'],text=True)
            used,total = map(int,memory.strip().split(','))
            observed = dict(stage=epoch,batch=batch_size,total_mib=total,device_used_mib=used,
                            peak_reserved_mib=torch.cuda.max_memory_reserved()//(1024**2),
                            peak_allocated_mib=torch.cuda.max_memory_allocated()//(1024**2),
                            examples_per_second=batch_size*(len(times)-1)/elapsed)
            (out/'probe.json').write_text(json.dumps(observed,indent=2))
            print('PROBE_COMPLETE',json.dumps(observed),flush=True)
            return
        bridge.eval()
        results = {k:eval_rows(pack[k][:32] if args.smoke else pack[k],k,epoch) for k in VAL}
        state = dict(bridge=bridge.state_dict(),head=student_head.state_dict(),tail=tail.state_dict(),
                     epoch=epoch,train_lock=lock['records_sha256'])
        save_to = out/f'epoch{epoch}.pt'
        torch.save(state,save_to.with_suffix('.part'))
        save_to.with_suffix('.part').replace(save_to)
        history.append(dict(epoch=epoch,results=results))
        history[-1].update(ranked=n_ranked,updates=step,samples=len(order),batch_size=batch_size)
        coverage += n_ranked
        (out/'history.json').write_text(json.dumps(history,indent=2))
        print('VALIDATION',epoch,json.dumps(results),flush=True)

    if args.rank_weight>0:
        assert coverage>0,'wrong-instance loss had no eligible supervision'
    if args.smoke or args.quick_from:
        return
    best = max(history,key=lambda e:sum(v['exp110']/v['n'] for v in e['results'].values()))
    chosen = best['epoch']
    checkpoint = out/f'epoch{chosen}.pt'
    manifest = dict(epoch=chosen,checksum=file_hash(checkpoint),source_train=lock['records_sha256'],
                    seed=args.seed,rank_weight=args.rank_weight,no_align=args.no_align,epoch_records=args.epoch_records,
                    warm_batch=args.warm_batch,joint_batch=args.joint_batch)
    (out/'selected.json').write_text(json.dumps(manifest,indent=2))
    print('MODEL_FROZEN',json.dumps(manifest),flush=True)
    saved = torch.load(checkpoint,map_location='cpu',weights_only=True)
    bridge.load_state_dict(saved['bridge'],strict=True)
    student_head.load_state_dict(saved['head'],strict=True)
    tail.load_state_dict(saved['tail'],strict=True)
    full = json.loads(gzip.decompress((source/'official_assets/records.json.gz').read_bytes()))
    official = {k:eval_rows(full[k],k,chosen,capture=True) for k in (*VAL,*TEST)}
    (out/'official_acc50.json').write_text(json.dumps(official,indent=2))
    print('OFFICIAL_8_COMPLETE',json.dumps(official),flush=True)


if __name__=='__main__':
    main()
