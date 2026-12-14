"""Isolated native78 dataset sidecar and training-loss integration.

No model mutation, launch, or optimizer on import. All objects originate from
the selected20% verified index. Native RGB/sampling/target masks stay intact.
"""
import copy,math,json,hashlib
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset
from pycocotools import mask as cm

def polygon_mask(row):
    h,w=row[1]['height'],row[1]['width']
    return torch.from_numpy(cm.decode(cm.merge(cm.frPyObjects(row[4],h,w))).copy()).bool()

def box_mask(row):
    h,w=row[1]['height'],row[1]['width'];x,y,bw,bh=map(int,row[2])
    m=torch.zeros(h,w,dtype=torch.bool)
    m[max(y,0):min(y+bh,h),max(x,0):min(x+bw,w)]=True
    return m

def region_coverage(masks):
    if masks.ndim!=3 or masks.shape[-2:]!=(384,384):raise ValueError('Expected Kx384x384')
    return F.avg_pool2d(masks.float()[:,None],16,16)[:,0].flatten(1)

def box_iou(a,b):
    a=torch.tensor(a,dtype=torch.float64);b=torch.tensor(b,dtype=torch.float64)
    a[2:]+=a[:2];b[2:]+=b[:2]
    inter=(torch.minimum(a[2:],b[2:])-torch.maximum(a[:2],b[:2])).clamp(min=0).prod()
    return float(inter/((a[2:]-a[:2]).prod()+(b[2:]-b[:2]).prod()-inter).clamp(min=1e-12))

class _PackedNativeTransform:
    def __init__(self,owner,native):self.owner=owner;self.native=native
    def __call__(self,sample):
        owner=self.owner
        if owner.active is None:raise RuntimeError('Sidecar used outside dataset item')
        ids=owner.candidates(owner.active);n=len(ids)
        masks=[sample['obj_mask']]
        masks.append(torch.stack([polygon_mask(owner.records[j]) for j in ids]))
        masks.append(torch.stack([box_mask(owner.records[j]) for j in ids]))
        sample['obj_mask']=torch.cat(masks)
        # The native transforms apply identical already-sampled geometry to all
        # channels. No geometry reconstruction or extra random draw is needed.
        result=self.native(sample);packed=result['obj_mask']
        if packed.shape!=(1+2*n,384,384):raise ValueError('Unexpected native mask layout')
        owner.last=dict(polygon=region_coverage(packed[1:1+n]),box=region_coverage(packed[1+n:]),
            target_polygon=packed[1:2].clone(),
            ann_ids=[owner.index['objects'][j]['ann_id'] for j in ids],
            full_image_patch=(F.max_pool2d(result['mask'][None,None].float(),16,16).flatten()==0),
            source_index=owner.index['rows'][owner.active]['source_index'])
        result['obj_mask']=packed[:1]  # Original native target, exactly preserved.
        return result

class InstanceDataset79(Dataset):
    def __init__(self,native_dataset,index):
        if len(native_dataset)!=index['selected_rows']:raise ValueError('Wrong selected dataset')
        if native_dataset.enable_seg_mask:raise ValueError('Base must retain original box supervision')
        self.index=index;self.native=copy.copy(native_dataset);self.active=None;self.last=None
        self.native.transform=_PackedNativeTransform(self,native_dataset.transform)
        self.byimage={};self.records={};self.row_object=[]
        firstpos={}
        for r in index['rows']:firstpos.setdefault(r['object_index'],r['position'])
        for o in index['objects']:
            j=o['object_index'];pos=firstpos[j]
            record=native_dataset.images[pos]
            if record[0]!=o['image'] or list(record[2])!=o['bbox']:raise ValueError('Object index mismatch')
            if 'polygon_sha256' in o and hashlib.sha256(json.dumps(record[4],sort_keys=True,separators=(',',':')).encode()).hexdigest()!=o['polygon_sha256']:raise ValueError('Polygon identity mismatch')
            self.records[j]=record;self.byimage.setdefault(o['image'],[]).append(j)
        for row,record in zip(index['rows'],native_dataset.images):
            o=index['objects'][row['object_index']]
            if record[0]!=o['image'] or list(record[2])!=o['bbox'] or record[3] not in o['phrases']:raise ValueError('Row lineage mismatch')
            self.row_object.append(row['object_index'])
    def __len__(self):return len(self.native)
    def candidates(self,i):
        target=self.row_object[i];o=self.index['objects'][target]
        phrase=' '.join(self.native.images[i][3].lower().split())
        others=[]
        for j in self.byimage[o['image']]:
            q=self.index['objects'][j]
            if j==target or phrase in {' '.join(p.lower().split()) for p in q['phrases']}:continue
            if box_iou(o['bbox'],q['bbox'])>=.95:continue
            others.append(j)
        return [target]+sorted(others,key=lambda j:self.index['objects'][j]['ann_id'])
    def __getitem__(self,i):
        if self.active is not None:raise RuntimeError('Reentrant sidecar access')
        self.active=i;self.last=None
        try:
            item=self.native[i]
            if self.last is None:raise RuntimeError('Native transform not invoked')
            return item,self.last
        finally:self.active=None;self.last=None

class Collate79:
    def __init__(self,native_collate):self.native_collate=native_collate
    def __call__(self,items):
        raw,side=zip(*items)
        return self.native_collate(list(raw)),list(side)

def competition_loss(scores,sidecars,*,region='polygon',rule='difference',margin=.05,temperature=.1,minimum_mass=1.):
    if scores.ndim!=2 or scores.shape!=(len(sidecars),576):raise ValueError('Expected Bx576 scores')
    if region not in ('polygon','box') or rule not in ('difference','whole'):raise ValueError('Unknown competition')
    if not all(math.isfinite(x) for x in [margin,temperature,minimum_mass]) or margin<0 or temperature<=0 or minimum_mass<=0:raise ValueError('Invalid loss constants')
    terms=[];pairs=0;valid_queries=0
    for s,meta in zip(scores.float(),sidecars):
        if not bool(torch.isfinite(s).all()):raise FloatingPointError('Nonfinite score')
        c=meta[region].to(device=s.device,dtype=torch.float32)
        if c.ndim!=2 or c.shape[1]!=576 or c.shape[0]<1 or not bool(torch.isfinite(c).all()) or not bool(((c>=0)&(c<=1)).all()):raise ValueError('Invalid region coverage')
        u=(c[:1]-c[1:]).clamp(min=0);v=(c[1:]-c[:1]).clamp(min=0)
        # Same coverage-difference eligibility for whole/difference controls.
        valid=(u.sum(-1)>=minimum_mass)&(v.sum(-1)>=minimum_mass)
        # All region/rule arms share the intersection of mask/box eligibility.
        # This prevents changed support from masquerading as a scoring benefit.
        other=meta['box' if region=='polygon' else 'polygon'].to(device=s.device,dtype=torch.float32)
        if other.shape!=c.shape or not bool(torch.isfinite(other).all()) or not bool(((other>=0)&(other<=1)).all()):raise ValueError('Invalid common control coverage')
        valid&=((other[:1]-other[1:]).clamp(min=0).sum(-1)>=minimum_mass)&((other[1:]-other[:1]).clamp(min=0).sum(-1)>=minimum_mass)
        if rule=='whole':u=c[:1].expand_as(c[1:]);v=c[1:]
        if not bool(valid.any()):terms.append(s.sum()*0);continue
        u=u[valid];v=v[valid];u=u/u.sum(-1,keepdim=True);v=v/v.sum(-1,keepdim=True)
        gap=((v-u)*s).sum(-1)
        logmean=torch.logsumexp((margin+gap)/temperature,0)-math.log(len(gap))
        terms.append(temperature*F.softplus(logmean));pairs+=len(gap);valid_queries+=1
    return torch.stack(terms).mean(),dict(valid_pairs=pairs,valid_queries=valid_queries,queries=len(sidecars))

def training_loss79(args,outputs,gt,original_mask,sidecars,interface,native_loss,*,weight=.1,region='polygon',rule='difference',mask_aux=False):
    """Call after native model forward. No change to forward/pooling or optimizer.
    Scheme 2 keeps competition active during frozen warmup. The original
    box auxiliary target is enabled independently by the historical schedule.
    """
    if not math.isfinite(weight) or weight<0:raise ValueError('Invalid competition weight')
    pred,contrast,scores,seg=outputs[:4]
    target_mask=original_mask
    if mask_aux:
        target_mask=torch.stack([s['target_polygon'] for s in sidecars]).to(original_mask.device)
    parts=native_loss(args,pred.float(),gt,target_mask,contrast,visu_sim=interface.mask_logits(scores),seg_mask=seg)
    if weight==0:return parts,dict(competition_skipped=True)
    added,stats=competition_loss(scores,sidecars,region=region,rule=rule)
    parts['loss_instance79']=weight*added
    return parts,stats
