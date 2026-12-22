"""CPU only. No backward, optimization, weights or real test predictions."""
import unittest,tempfile,copy,torch
from pathlib import Path
from PIL import Image
from data87 import SPLITS,VAL,TEST,audit,name,pairs_for,subset
from pipeline87 import Mixed87,metrics
from run87 import macro,select
from edge84 import Edge84,sample
from auxiliary_interface78 import AuxiliaryInterface78
def row(i):
    return dict(image_id=i,width=12,height=10,expressions=['alpha','beta'],
                bbox=[1,1,8,8],mask=[[1,1,9,1,1,9]])
def fixture():return {k:[row(i+1)] for i,k in enumerate(SPLITS)}

class Audit(unittest.TestCase):
    def test_global(self):
        db=fixture()
        db['train'] += [row(2),row(6),dict(row(20),mask=[])]
        db[VAL[1]].append(row(6))
        plan,report=audit(db)
        self.assertEqual(plan['train'],[0])
        self.assertEqual(plan[VAL[1]],[0])
        self.assertEqual(report['invalid_mask_indices'],[3])
        self.assertEqual(report['train_excluded_images'],3)
    def test_alias(self):
        with tempfile.TemporaryDirectory() as d:
            folder=Path(d)
            db=fixture()
            db['train'].append(row(10))
            for i in range(1,11):Image.new('RGB',(12,10),((6 if i==10 else i)*18,40,70)).save(folder/name(i))
            plan,report=audit(db,folder)
            self.assertEqual(plan['train'],[0])
            self.assertEqual(report['pixel_duplicate_ids'],1)
    def test_invalid(self):
        for choice in ('missing','empty','conflict','overlap'):
            db=fixture()
            if choice=='missing':del db[TEST[3]]
            if choice=='empty':db['train'][0]['expressions']=[]
            if choice=='conflict':db['train'].append(dict(row(2),height=14))
            if choice=='overlap':db['train']=[row(3)]
            with self.assertRaises(ValueError):audit(db)
    def test_sampling(self):
        db=fixture()
        db['train']=[row(i) for i in range(20,50) for _ in range(2)]
        idx=subset(db['train'],list(range(60)),20,87001)
        self.assertEqual(len(idx),12)
        self.assertTrue(all(i^1 in idx for i in idx))
        p=pairs_for(db,'train',idx,1,7)
        self.assertEqual(p,pairs_for(db,'train',idx,1,7))
        self.assertEqual(sorted(j for j,q in p),idx)
        self.assertEqual(len(pairs_for(db,'train',idx)),24)
        with self.assertRaises(ValueError):pairs_for(db,TEST[0],[0],0)
    def test_masks(self):
        with tempfile.TemporaryDirectory() as d:
            db=fixture()
            Image.new('RGB',(12,10)).save(Path(d)/name(1))
            def transform(t):return dict(t,mask=None)
            def pixels(mode):return int(Mixed87(db,'train',[(0,0)],Path(d),transform,mode)[0][4].sum())
            self.assertEqual(pixels('none'),0)
            self.assertTrue(0<pixels('mask')<pixels('box')==64)
    def test_bootstrap(self):
        from paired87 import intervals
        import numpy as np
        x=np.array([[.5,.6,.7]]*5)
        b=intervals(x,[1,1,2,2,3],100)
        self.assertTrue(np.allclose(b['pp'],[.5,.6,.7]))
        self.assertTrue(np.allclose(b['ci95'],[[.5,.5],[.6,.6],[.7,.7]]))
    def test_stage(self):
        import zipfile
        from stage87 import stage
        db=fixture()
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)
            with zipfile.ZipFile(p/'a.zip','w') as z:
                for i in range(1,10):
                    z.writestr('train2014/'+name(i),b'abc')
                z.writestr('../bad',b'bad')
            self.assertEqual(stage(p/'a.zip',db,p/'imgs'),9)
            self.assertFalse((p/'bad').exists())
            (p/'imgs'/name(3)).write_bytes(b'x')
            with self.assertRaises(ValueError):stage(p/'a.zip',db,p/'imgs')
    def test_selection(self):
        m={k:dict(acc50=s) for k,s in zip(VAL,(80.,81.,85.))}
        self.assertEqual(macro(m),82.)
        m[TEST[0]]=dict(acc50=99.)
        with self.assertRaises(ValueError):macro(m)
        self.assertEqual(select([dict(epoch=i,stage='full',score=1) for i in (3,1)],'full')['epoch'],1)
    @torch.no_grad()
    def test_modules(self):
        a=AuxiliaryInterface78('S')
        b=torch.tensor([[.5,.5,.3,.4]])
        wh=torch.tensor([[640,480]])
        s=torch.linspace(-1,1,576).view(1,576)
        self.assertTrue(torch.allclose(a.pool_weights(s).sum(1),torch.ones(1)))
        feat=sample(b,wh,s,a.positive_scale(),a.bias)
        self.assertEqual(tuple(feat.shape),(1,4,59))
        e=Edge84()
        self.assertEqual(sum(p.numel() for p in e.parameters()),3713)
        self.assertTrue(torch.equal(e(feat,b),b))
        self.assertEqual(metrics(b,b)['acc50'],100.)
if __name__=='__main__':unittest.main()

