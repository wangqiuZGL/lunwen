"""Continue the selected 111 model with shared response and four-edge refinement."""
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
from pathlib import Path

import torch
import torch.nn.functional as F

from full_head110 import (
    FeatureBridge,configure_phase,decode_box_and_mask,original_target,score_stretched,stretched_box,
)

from joint112 import SharedResponse, mask_on_canvas, padded_box, refine_box, unpack_native

INITIAL_SHA = '382c95d31fffee90cfe1c808c5fd9bddabaf3dd1f05c98078a96c118ffa2584a'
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
    parser.add_argument('--seed',type=int,default=11001)
    parser.add_argument('--initial',type=Path,required=True)
    parser.add_argument('--negative-file',type=Path,required=True)
    parser.add_argument('--rank-weight',type=float,default=.25)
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
    from edge84 import Edge84, sample as edge_profiles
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
    records_root = source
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
    if args.smoke:
        qty = 128
        hard = [r for r in training if r['row'] in rank_pairs][:qty//2]
        remaining = [r for r in training if r['row'] not in rank_pairs]
        random.Random(args.seed).shuffle(remaining)
        training = hard+remaining[:qty-len(hard)]
    if args.probe_stage is not None:
        cap = (args.warm_batch if args.probe_stage==1 else args.joint_batch)*6
        if args.probe_stage == 3:
            positives = [row for row in training if row['row'] in rank_pairs][:6]
            training = positives + random.Random(args.seed).sample(
                [row for row in training if row['row'] not in rank_pairs], cap-len(positives))
        else:
            training = random.Random(args.seed).sample(training, cap)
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
    snapshot = json.loads(args.initial.with_name('selected.json').read_bytes())
    assert file_hash(args.initial) == snapshot['checksum'] == INITIAL_SHA
    assert snapshot['source_train'] == lock['records_sha256']
    initial = torch.load(args.initial, map_location='cpu', weights_only=True)
    assert initial['train_lock'] == lock['records_sha256'] and initial['epoch'] == snapshot['epoch']
    bridge.load_state_dict(initial['bridge'], strict=True)
    student_head.load_state_dict(initial['head'], strict=True)
    tail.load_state_dict(initial['tail'], strict=True)
    del initial
    response = SharedResponse(student_head.query_generation.query_embed.embedding_dim).cuda()
    edge = Edge84().cuda()
    opt = torch.optim.AdamW([
        dict(params=bridge.parameters()),
        dict(params=student_head.parameters()),
        dict(params=tail.parameters()),
        dict(params=list(response.parameters())+list(edge.parameters())),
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
        return unpack_native(original.net, tokens)

    def joint_forward(student, ids, pad):
        visual, words, score, patches = student_features(student, ids, pad)
        wh = student['wh'].cuda()
        valid = student['valid'].cuda().reshape(-1,24,24)
        residual, region = response(score, patches, valid)
        v, w = bridge(visual, words, wh)
        output = decode_box_and_mask(student_head, v, w, pad, residual)
        output['coarse'] = output['box']
        output['box'] = refine_box(edge, edge_profiles, output['coarse'], wh, score, response)
        return output, region, valid, v, w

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
        _,_,ids,pad = inputs_for(*sample)
        examples = sample[1]
        wh = examples['wh'].cuda()
        visual, words, _, _ = student_features(examples, ids, pad)
        v, w = bridge(visual, words, wh)
        reference = decode_box_and_mask(student_head, v, w, pad)
        joint, logits, valid, _, _ = joint_forward(examples, ids, pad)
        torch.testing.assert_close(joint['box'],reference['box'],atol=0,rtol=0)
        torch.testing.assert_close(joint['mask'],reference['mask'],atol=0,rtol=0)
        widths = torch.tensor([[192,384],[384,384],[384,128]],device=wh.device)
        boxes = reference['box'][:3]
        torch.testing.assert_close(stretched_box(padded_box(boxes,widths),widths),boxes,atol=2e-6,rtol=1e-5)
        assert logits.shape == valid.shape and (valid.sum((1,2)) > 0).all()
        assert torch.isfinite(logits).all()
    print('JOINT_INITIAL_PARITY_OK',len(image),flush=True)

    def eval_rows(rows,name,epoch,capture=False):
        ready = [dict(r,mask=val_sidecar[name][str(r['row'])]) for r in rows]
        preds,labels = [],[]
        with torch.no_grad():
            for teacher,student in batches_for(ready,f'eval_{name}'):
                _,_,ids,pad = inputs_for(teacher,student)
                output, _, _, _, _ = joint_forward(student, ids, pad)
                wh = student['wh'].cuda()
                truth = student['pixel_gt'].cuda()
                labels.append(student['row'])
                preds.append(torch.stack((score_stretched(output['box'],truth,wh),
                                          score_stretched(output['coarse'],truth,wh)),dim=1).cpu())
        indexes = torch.cat(labels)
        score, coarse_score = torch.cat(preds).unbind(1)
        assert indexes.tolist()==[r['row'] for r in rows]
        previous = torch.load(source/'official107'/f'{name}.pt',map_location='cpu',weights_only=True)
        assert torch.equal(previous['row'][indexes],indexes)
        assert previous['image'][indexes].tolist()==[r['image_id'] for r in rows]
        old = previous['iou'][indexes,2]
        new_hit,old_hit = score>=.50,old>=.50
        result = dict(n=len(old),exp107=int(old_hit.sum()),exp110=int(new_hit.sum()),
                      rescued=int((new_hit&~old_hit).sum()),damaged=int((~new_hit&old_hit).sum()),
                      severe_rescued=int((new_hit&(old<.30)).sum()),
                      coarse_hits=int((coarse_score>=.50).sum()),
                      refined_rescued=int((new_hit&(coarse_score<.50)).sum()),
                      refined_damaged=int((~new_hit&(coarse_score>=.50)).sum()))
        if capture:
            torch.save(dict(row=indexes,exp110_iou=score,exp107_iou=old,coarse_iou=coarse_score),out/f'e{epoch}_{name}.pt')
        return result

    schedule = (args.probe_stage,) if args.probe_stage is not None else range(1,4 if args.smoke else EPOCHS+1)
    history = []
    coverage = 0
    for epoch in schedule:
        alignment_weight = configure_phase(original.net.beit3,student_head,opt,epoch)
        tuning = epoch > 2
        bridge.requires_grad_(tuning)
        bridge.train(tuning)
        opt.param_groups[-1]['lr'] = 8e-5 if tuning else 3e-4
        if not tuning:
            alignment_weight = 0.
        response.train()
        edge.train()
        order = list(training)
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
            output, region_logits, valid, v, w = joint_forward(student, ids, pad)
            wh = student['wh'].cuda()
            xyxy = original_target(student['pixel_gt'].cuda().float(),wh)
            tl,br = xyxy.chunk(2,dim=1)
            target = torch.cat(((tl+br)/2/wh,(br-tl)/wh),1)
            decoded = np.stack([decode_rle(m) for m in data['gt_mask_rle']])
            assert decoded.shape==(len(wh),320,320)
            stretched_mask = torch.from_numpy(decoded).cuda().float()
            region = F.interpolate(stretched_mask[:,None],size=output['mask'].shape[-2:],mode='area')[:,0]
            canvas_mask = mask_on_canvas(stretched_mask, wh)
            conditional = (canvas_mask / valid.clamp_min(1e-4)).clamp(0, 1)
            ssc_loss = (F.binary_cross_entropy_with_logits(region_logits, conditional, reduction='none')
                        * valid).sum() / valid.sum().clamp_min(1)
            if alignment_weight:
                tv,tt,_ = teacher_features(img,ids,pad)
                alignment = F.smooth_l1_loss(v,tv)+F.smooth_l1_loss(w[~pad.bool()],tt[~pad.bool()])
            else:
                alignment = 0.
            masks = output['mask'].sigmoid().flatten(1)
            pixels = region.flatten(1)
            dice = 1-((2*(masks*pixels).sum(1)+1)/(masks.sum(1)+pixels.sum(1)+1)).mean()
            loss = (.35*box_loss(output['coarse'],target)+.65*box_loss(output['box'],target)
                    +.4*F.binary_cross_entropy_with_logits(output['mask'],region)
                    +.4*dice+alignment_weight*alignment+.12*ssc_loss)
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
                for part in (response.query, edge.delta):
                    assert any(p.grad is not None and p.grad.abs().max()>0 for p in part.parameters())
                print('SSC_AND_FESR_GRADIENT_OK',epoch,flush=True)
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
            if use_rank:
                assert n_ranked>0,'Joint probe did not exercise wrong-instance supervision'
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
        response.eval()
        edge.eval()
        results = {k:eval_rows(pack[k][:32] if args.smoke else pack[k],k,epoch) for k in VAL}
        state = dict(bridge=bridge.state_dict(),head=student_head.state_dict(),tail=tail.state_dict(),
                     response=response.state_dict(),edge=edge.state_dict(),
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
    if args.smoke:
        return
    best = max(history,key=lambda e:sum(v['exp110']/v['n'] for v in e['results'].values()))
    chosen = best['epoch']
    checkpoint = out/f'epoch{chosen}.pt'
    manifest = dict(epoch=chosen,checksum=file_hash(checkpoint),source_train=lock['records_sha256'],
                    seed=args.seed,rank_weight=args.rank_weight,initial_sha=INITIAL_SHA,
                    warm_batch=args.warm_batch,joint_batch=args.joint_batch)
    (out/'selected.json').write_text(json.dumps(manifest,indent=2))
    print('MODEL_FROZEN',json.dumps(manifest),flush=True)
    saved = torch.load(checkpoint,map_location='cpu',weights_only=True)
    bridge.load_state_dict(saved['bridge'],strict=True)
    student_head.load_state_dict(saved['head'],strict=True)
    tail.load_state_dict(saved['tail'],strict=True)
    response.load_state_dict(saved['response'],strict=True)
    edge.load_state_dict(saved['edge'],strict=True)
    full = json.loads(gzip.decompress((source/'official_assets/records.json.gz').read_bytes()))
    official = {k:eval_rows(full[k],k,chosen,capture=True) for k in (*VAL,*TEST)}
    (out/'official_acc50.json').write_text(json.dumps(official,indent=2))
    print('OFFICIAL_8_COMPLETE',json.dumps(official),flush=True)


if __name__=='__main__':
    main()
