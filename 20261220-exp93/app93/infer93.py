"""CPU inference for one image and sentence, no dataset required."""
import hashlib
import json
from PIL import Image
import torch
from data93 import geometry,load_image
from frozen91 import read_weights,require,MODEL,HEADS,SPM
from model93 import Net
from readout82 import xy


@torch.no_grad()
def one(net,path,text):
    with Image.open(path) as f:
        im=f.convert('RGB')
    r=dict(width=im.width,height=im.height)
    digest=hashlib.sha256(str(im.size).encode()+im.tobytes()).hexdigest()
    x=load_image(path,r,digest)
    wh=torch.tensor([im.size])
    o=net(x[None],[text],wh)
    s,_,_,l,t=geometry(r)
    box=(xy(o['box'])[0]-torch.tensor([l,t,l,t])*1./384)*(384/s)
    return torch.minimum(box.clamp_min(0),wh[0].repeat(2)).tolist()


def predict(a):
    torch.set_num_threads(4)
    state=read_weights(a.checkpoint)
    p=state['identity']['protocol']
    require((p['experiment'],p['model'],p['edge'],p['spm'])==(93,MODEL,HEADS,SPM),'checkpoint')
    net=Net(a.base,a.spm).eval()
    net.restore(state['delta'])
    out=dict(arm=state['identity']['arm'],epoch=state['epoch'],xyxy_pixels=one(net,a.image,a.text))
    a.out.write_text(json.dumps(out,allow_nan=False),encoding='utf8')
    print(out)
