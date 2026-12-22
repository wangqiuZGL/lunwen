"""Explicit opt-in validation only. Run from exp97 with an adjacent exp98 directory."""
from pathlib import Path
import sys,itertools,json,time
import torch
sys.path.insert(0,str(Path.cwd()))
from run97 import check,base,cfg,images,sha,Corpus,Samples,PooledGround
from data95 import VAL
from train import loader,log,save,write
from geometry95 import overlap
D=Path(__file__).resolve().parent

@torch.no_grad()
def evaluate():
    assert __debug__ and torch.__version__.split('+')[0]=='2.0.0'
    check()
    assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    torch.backends.cuda.matmul.allow_tf32=True
    torch.set_num_threads(2)
    files={'P':(D/'model96.pt','df88f5b2d2624030a5d9715895045b18ea7f4bc158a135515a719c8902bab4b7'),
           'R':(Path('R/model10.pt'),'6099ab0cd0790713203bf8dfeb007fc11eae3853c261a82ac90d7ddc036dad14')}
    nets={}
    read=lambda f:torch.load(f,map_location='cpu',weights_only=True)
    for tag,(path,digest) in files.items():
        assert sha(path)==digest
        net=PooledGround(base)
        net.load_state_dict(read(path),strict=True)
        nets[tag]=net.eval().cuda()
    refs={'P':read('reference/val10.pt'),'R':read('R/val10.pt')}
    c=Corpus(cfg)
    start=time.monotonic()
    results={}
    for split in VAL:
        collected=[]
        for i,b in enumerate(loader(Samples(c,images,split=split),32)):
            x=b['image'].cuda(non_blocking=True)
            wh=b['wh'].cuda(non_blocking=True)
            with torch.autocast('cuda',torch.bfloat16):
                o={k:net(x,b['text'],wh) for k,net in nets.items()}
            pred={}
            for a,z,h in itertools.product('PR',repeat=3):
                pred[a+z+h]=nets[h].edge.refine(o[a][0][0],wh,o[z][2],1.,0.).cpu()
            for tag in 'PR':
                ref=refs[tag][split]
                take=slice(i*32,i*32+len(x))
                for key in ('gt','id','row'):assert torch.equal(b[key],ref[key][take])
                torch.testing.assert_close(pred[tag*3],o[tag][1].cpu(),rtol=1e-4,atol=2e-5)
                torch.testing.assert_close(o[tag][0][0].cpu(),ref['coarse'][take],rtol=1e-4,atol=2e-5)
                torch.testing.assert_close(pred[tag*3],ref['box'][take],rtol=1e-4,atol=2e-5)
                for t in (.5,.75):
                    assert torch.equal(overlap(pred[tag*3],b['gt'])>=t,overlap(ref['box'][take],b['gt'])>=t)
                pred['z'+tag]=o[tag][2].cpu()
                pred['c'+tag]=o[tag][0][0].cpu()
            pred.update({k:b[k] for k in ('row','id','wh','gt')})
            collected.append(pred)
            if i%50==0:log(split,i+1,round(time.monotonic()-start,1))
        block={k:torch.cat([d[k] for d in collected]) for k in collected[0]}
        assert block['row'].tolist()==c.idx[split]
        save(block,D/(split+'.pt'))
        results[split]={}
        for name in map(''.join,itertools.product('PR',repeat=3)):
            score=overlap(block[name],block['gt'])
            assert torch.isfinite(score).all()
            results[split][name]=[100*float(t.double().mean()) for t in (score>=.5,score>=.75,score)]
        write(results,D/'summary98.json')
        log(split,results[split])
    log('done, no optimization',round(time.monotonic()-start,1))
if __name__=='__main__':
    if sys.argv[1:]!=['--validate-only'] or not __debug__:raise SystemExit('requires --validate-only and assertions')
    evaluate()
