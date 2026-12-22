"""Optional server CPU preflight before renting GPU hardware. No training, uploads or downloads."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
from run97 import cfg,images,base,check_schedules,Corpus,check,sha,read

if __name__=='__main__':
    if not __debug__:raise RuntimeError('assertions required')
    plan=check()
    for name,digest in [
        ('beit3.spm','6f5e2fefcf793761a76a6bfb8ad35489f9c203b25557673284b6d032f41043f4'),
        ('beit3_base_indomain_patch16_224.pth','6bd34b5c94c5eb8f887756db0ac6c65e0a8ecc8d55fb08e3099e8f55838c1818')]:
        assert sha(base/name)==digest,base/name
    assert images.is_dir(),images
    corpus=Corpus(cfg)
    check_schedules(corpus,plan)
    ids={corpus.train[j]['image_id'] for j in corpus.fit['pilot']}
    ids.update(r['image_id'] for split in corpus.val.values() for r in split)
    assert {str(i):corpus.rgb[i] for i in ids}==read('images96.json')
    import check_images97
    print('Assets verified, GPU probe still required')
