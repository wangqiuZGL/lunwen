from pathlib import Path
import torch,json,numpy as np,hashlib
from edge84 import Edge84,sample
from consensus82 import clip
torch.set_num_threads(3)
home=Path(__file__).resolve().parent
root=home.parents[1]
def load(path):return torch.load(path,map_location='cpu',weights_only=True)
def xy(z):
    z=z.numpy()
    return np.concatenate([z[:,:2]-z[:,2:]/2,z[:,:2]+z[:,2:]/2],axis=1)
report=json.loads((home/'metrics85.json').read_text())
for split in ['val','testA','testB']:
    ref=root/'refine-logs/20261212-full-S/completed_actual/training'/('selected_'+split)
    ann=load(root/'refine-logs/20261211-single78/actual/single_group_evidence78/assets/splits/unc+'/('unc+_'+split+'.pth'))
    rows=json.loads((ref/'manifest.json').read_text())
    base=load(ref/'predictions.pt')
    assert len(rows)==len(ann)==len(base['target'])
    gt=xy(base['target'])
    d=load(home/(split+'.pt'))
    assert torch.equal(d['target'],base['target'])
    assert float((d['pred']-base['pred']).abs().max())<2e-4
    for i,(r,row) in enumerate(zip(ann,rows)):
        assert r[0]==row['image'] and r[3]==row['phrase']
        w,h=r[1]['width'],r[1]['height']
        assert d['wh'][i].tolist()==[w,h]
        scale=384/max(w,h)
        x,y,dx,dy=map(int,r[2])
        left,top=(384-round(w*scale))//2,(384-round(h*scale))//2
        expected=(np.array([x,y,x+dx,y+dy])*scale+[left,top,left,top])/384
        assert abs(expected-gt[i]).max()<1e-6
    def calc(p):
        r=xy(p).clip(0,1)
        inter=(np.minimum(r[:,2:],gt[:,2:])-np.maximum(r[:,:2],gt[:,:2])).clip(0).prod(1)
        s=inter/((r[:,2:]-r[:,:2]).prod(1)+(gt[:,2:]-gt[:,:2]).prod(1)-inter)
        return np.array([np.mean(s>=.5),np.mean(s>=.75),s.astype(float).mean()])*100
    assert np.allclose(calc(base['pred']),report[split]['S']['metrics'],atol=1e-5,rtol=0)
    pred=load(home/'results'/(split+'_pred.pt'))
    for mode in ['geometry','edge']:
        f=sample(d['pred'],d['wh'],d['scores'],d['scale'],d['bias'],mode)
        metrics=[]
        for seed in [84001,84002,84003]:
            k=f'{mode}_{seed}'
            data=load(home/'results'/(k+'.pt'))
            assert len(data['losses'])==10 and data['seed']==seed and data['mode']==mode
            net=Edge84()
            net.load_state_dict(data['state'],strict=True)
            with torch.no_grad():
                result=clip(net(f,d['pred']),d['wh'].double()).float()
            assert torch.allclose(result,pred[k]['clipped'],atol=2e-5)
            m=calc(pred[k]['clipped'])
            assert np.allclose(m,report[split][k]['metrics'],rtol=0,atol=1e-5)
            metrics.append(m)
        assert np.allclose(np.mean(metrics,0),report[split][mode]['metrics'],atol=1e-5)
        print(split,mode,np.mean(metrics,0).round(4))
print('verified all labels and all six heads across three splits')
