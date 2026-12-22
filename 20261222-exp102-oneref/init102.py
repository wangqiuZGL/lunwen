"""OneRef MRefM -> model-only CPU artifact -> fresh 91 / 96-P backbone."""
import argparse,hashlib,json
from pathlib import Path
import torch
import torch.nn.functional as F
from fetch import D,T,DEST,SHA,SIZE,digest,URL
POS='beit3.encoder.embed_positions.A.weight'
PACK=T/'mrefm_base_384_backbone.pt'
R=D.parent
def check(ok,message):
    if not ok:raise ValueError(message)
def tensor_digest(state):
    h=hashlib.sha256()
    for k,v in sorted(state.items()):
        h.update(str((k,list(v.shape),str(v.dtype))).encode())
        h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()
def core(state):
    return {k:v for k,v in state.items() if k.startswith('beit3.')}
def shape(state):
    return {k:list(v.shape) for k,v in state.items()}
def export():
    check(DEST.stat().st_size==SIZE and digest(DEST)==SHA,'OneRef file hash')
    unsafe=set(torch.serialization.get_unsafe_globals_in_checkpoint(DEST))
    check(unsafe<={'argparse.Namespace'},'unexpected serialized type')
    with torch.serialization.safe_globals([argparse.Namespace]):
        obj=torch.load(DEST,weights_only=True,map_location='cpu',mmap=True)
    raw=obj['model']
    old=json.loads((R/'20261217-oneref88/rec.json').read_bytes())
    check(obj['epoch']==109 and not obj['args'].use_regress_box,'wrong stage')
    check(shape(raw)==old['model'] and len(raw)==508,'archive geometry')
    w=core(raw)
    check(len(w)==491,'missing backbone')
    for k,v in w.items():
        check(v.dtype==torch.float32 and torch.isfinite(v).all(),k)
    path91=R/'20261218-full91/completed/full_20.pt'
    check(digest(path91)=='2435e8bc0002a091c223231c95586f026752ecfdc27d64144e800dee8e0813d1','91 reference')
    ref=core(torch.load(path91,weights_only=True,map_location='cpu',mmap=True)['model'])
    check(shape(w)==shape(ref),'91 mismatch')
    info=dict(source=URL,sha256=SHA,epoch=obj['epoch'],ignored=sorted(set(raw)-set(w)),
              matched91=len(w),parameters=sum(v.numel() for v in w.values()),backbone_sha256=tensor_digest(w))
    tmp=PACK.with_suffix('.tmp')
    torch.save({'model':w},tmp)
    tmp.replace(PACK)
    info['pack_sha256']=digest(PACK)
    (D/'export.json').write_text(json.dumps(info,indent=2)+'\n')
    print(info)
def read_pack(path=PACK,manifest=D/'export.json'):
    info=json.loads(manifest.read_bytes())
    check(info['sha256']==SHA and digest(path)==info['pack_sha256'],'wrong pack')
    w=torch.load(path,weights_only=True,map_location='cpu')['model']
    check(len(w)==491 and len(core(w))==491 and tensor_digest(w)==info['backbone_sha256'],'backbone digest')
    return w
def adapt(w,size):
    check(size in (384,448),'unsupported resolution')
    p=w[POS]
    check(p.shape==(579,768),'source positions')
    if size==384:return w
    g=F.interpolate(p[3:].T.reshape(1,768,24,24),size=28,mode='bicubic',align_corners=False)
    pos=torch.cat((p[:3],g.flatten(2)[0].T))
    check(torch.isfinite(pos).all() and torch.equal(pos[:3],p[:3]),'positions')
    return {**w,POS:pos}
@torch.no_grad()
def apply_backbone(net,w,size):
    # Call before the first optimizer step and before any adapter restore.
    if size==448:
        enc=net.encoder
        dst={k:getattr(enc,v) for k,v in enc.names.items()}
        check(all(m.up.weight.count_nonzero()==0 for m in enc.lora.values()),'LoRA already trained')
    else:
        dst=core(net.state_dict())
    src=adapt(w,size)
    check(len(src)==491 and shape(src)==shape(dst),'keys or geometry')
    for k,v in dst.items():
        check(v.dtype==src[k].dtype==torch.float32 and v.device.type=='cpu',k)
    changed=sum(not torch.equal(dst[k],src[k]) for k in dst)
    for k,v in dst.items():v.copy_(src[k])
    fingerprint=tensor_digest(dst)
    check(fingerprint==tensor_digest(src),'copy failed')
    return dict(count=len(dst),changed=changed,size=size,source_sha256=SHA,loaded_sha256=fingerprint)
if __name__=='__main__':
    torch.set_num_threads(2)
    export()
