import unittest,tempfile,json,torch
from pathlib import Path
from start90 import context,guard
from core90 import batches,clip
from backup90 import stage
from runtime_state78 import atomic_checkpoint,atomic_json
from data87 import pairs_for
class Protocol(unittest.TestCase):
    def test_batch(self):
        for stage_name,expected in [('warm',(64,512,223)),('full',(16,32,3554))]:
            micro,total=batches(stage_name)
            self.assertEqual((micro,total,(113701+total-1)//total),expected)
            self.assertEqual(total%micro,0)
    def test_snapshot(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'run';p.mkdir()
            for n in ('identity','probe','history'):atomic_json(p/(n+'.json'),{})
            for f in ['full_1.pt','full_2.pt','latest.pt']:atomic_checkpoint(p/f,dict(a=torch.ones(1)))
            folder=stage(p,'full2','full_2.pt')
            (p/'full_1.pt').unlink()
            atomic_checkpoint(p/'latest.pt',dict(a=torch.zeros(1)))
            self.assertFalse((folder/'full_1.pt').exists())
            self.assertEqual(torch.load(folder/'latest.pt',weights_only=True)['a'].item(),1)
    def test_wrong_weights(self):
        with tempfile.TemporaryDirectory() as d:
            ctx=context('S','check',Path(d),Path(d),None)
            ctx.init.write_bytes(b'unknown upstream checkpoint')
            with self.assertRaisesRegex(ValueError,'generic'):guard(ctx)
    def test_clip(self):
        t=torch.tensor([[.5,.5,.75,.75]],dtype=torch.float64)
        self.assertTrue(torch.allclose(clip(t,torch.tensor([[640.,320.]],dtype=torch.float64)),torch.tensor([[.5,.5,.75,.5]],dtype=t.dtype)))
    def test_no_test_updates(self):
        with self.assertRaises(ValueError):pairs_for([], 'testA_refcoco_unc',[],0,87001)
if __name__=='__main__':unittest.main()
