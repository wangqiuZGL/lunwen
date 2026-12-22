"""Generate isolated 448 adapters from local experiment 93, no changes to the source."""
from pathlib import Path
p=Path(__file__).resolve().parent
s=p.parent/'20261220-exp93/app93'
def read(n):return (s/(n+'.py')).read_text(encoding='utf-8')
def save(n,x): (p/(n+'.py')).write_text(x,encoding='utf-8')
d=read('data93').replace('from frozen91 import require,sha','from helpers import require,sha')
d=d.replace('384','448').replace('arange(24)','arange(28)').replace('mask48','mask56')
assert read('data93').split('PIN=')[1].split('def checked')[0]==d.split('PIN=')[1].split('def checked')[0]
save('data95',d)
save('helpers',read('frozen91').split('class Frozen91')[0].replace('from edge84 import Edge84','').replace('Locked inference adapter for the 91 checkpoint. No native training entry points.','Checks reused from 93.').split("MODEL=")[0]+read('frozen91').split('class Frozen91')[0].split('SEEDS=(84001,84002,84003)')[1])
save('geometry95',read('geometry93')+'\n'+read('consensus82').split('def clip')[1].split('class Consensus82')[0].replace('(p,wh):','def clip(p,wh):').replace('384','448'))
save('edge95',read('edge84').replace('from readout82 import xy','from geometry95 import xy').replace('from consensus82 import clip','from geometry95 import clip').replace('384','448').replace('arange(24','arange(28').replace('24,24','28,28'))
z=read('model93')
block=z[z.index('    def tokens'):z.index('        ds,dv=')]
for a,b in [('384','448'),('577','785'),('579','787'),('641','805'),('62','18'),('2:66','2:22')]:block=block.replace(a,b)
block=block.replace('        return torch.tensor(tt,device=device)','        return torch.tensor(tt,device=device)')
save('backbone95',"""import torch, sentencepiece
from torch import nn
from torch.nn import functional as F
from helpers import require,read_weights,sha
from pathlib import Path
"""+z[z.index('class LowRank'):z.index('class Pyramid')].replace('16','32')+"""
class Backbone(nn.Module):
    def __init__(self,assets):
        super().__init__()
        path=assets/'beit3_base_indomain_patch16_224.pth'
        require(sha(path)=='6bd34b5c94c5eb8f887756db0ac6c65e0a8ecc8d55fb08e3099e8f55838c1818','initial weights')
        require(sha(assets/'beit3.spm')=='6f5e2fefcf793761a76a6bfb8ad35489f9c203b25557673284b6d032f41043f4','SPM')
        self.sp=sentencepiece.SentencePieceProcessor(model_file=str(assets/'beit3.spm'))
        w=read_weights(path)['model']
        k='beit3.encoder.embed_positions.A.weight'
        old=w[k].float()
        grid=F.interpolate(old[3:].T.reshape(1,768,14,14),size=28,mode='bicubic',align_corners=False)
        w[k]=torch.cat([old[:3],grid.flatten(2)[0].T])
        self.names={}
        for i,(k,v) in enumerate(w.items()):
            if k.startswith('beit3.'):
                self.names[k]='fixed'+str(i)
                self.register_buffer(self.names[k],v.float(),persistent=False)
        self.lora=nn.ModuleDict()
        for i in range(12):
            for proj in ('q','k','v','out'):
                for branch in ('A','B'):
                    name=f'beit3.encoder.layers.{i}.self_attn.{proj}_proj.{branch}'
                    assert w[name+'.weight'].shape==(768,768)
                    self.lora[name.replace('.','_')]=LowRank(768,768)

"""+block+"""        return layers,words,pad
""")
