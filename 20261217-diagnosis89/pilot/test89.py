import sys, tempfile, unittest, json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'20261217-mixed87'))
import pilot89 as v
a=Path(__file__).resolve().parents[2]/'20261217-mixed87/launch/runs/mixed20_S_box_87001'
h=v.read(a/'history.json')
class Tests(unittest.TestCase):
    def test_counts(self):
        n=22933
        sizes=[min(16,n-j) for j in range(0,n,16)]
        self.assertEqual(sum(sizes),n)
        for total,expected in [(192,120),(32,717)]:
            seen=0
            coeff=0.
            steps=0
            for size in sizes:
                window=min(total,n-(seen//total)*total)
                coeff+=size/window
                seen+=size
                if seen%total==0 or seen==n:
                    self.assertAlmostEqual(coeff,1.)
                    steps+=1
                    coeff=0.
            self.assertEqual(steps,expected)
    def test_wrong_baseline(self):
        import copy
        row=copy.deepcopy(h[2])
        row['val'][v.VAL[0]]['n']-=1
        with self.assertRaises(ValueError):
            v.compare(h,[row])
    def test_B_gate(self):
        with tempfile.TemporaryDirectory() as t,patch.object(v,'ROOT',Path(t)),patch.object(v,'B',Path(t)):
            p=Path(t)
            (p/'state').write_text('EXIT 137 pilotMask87/heads')
            with self.assertRaises(RuntimeError):v.gate()
            (p/'state').write_text('pilotMask87/val')
            with patch.object(v.time,'sleep',side_effect=TimeoutError):
                with self.assertRaises(TimeoutError):v.gate()
            (p/'state').write_text('EXIT 0 complete')
            (p/'identity.json').write_text('{}')
            for name in ['heads_lock','lock']:
                (p/(name+'.json')).write_text(json.dumps(dict(id=v.json_sha({}))))
            (p/'val.json').write_text(json.dumps({k:dict(edge=dict(acc50=0)) for k in v.VAL}))
            with patch.object(v.subprocess,'check_output',return_value='1100'),patch.object(v.time,'sleep',side_effect=TimeoutError):
                with self.assertRaises(TimeoutError):v.gate()
            with patch.object(v.subprocess,'check_output',return_value='1'):v.gate()
    def test_two_epochs(self):
        class Model(torch.nn.Linear):
            def cuda(self):return self
        ctx=SimpleNamespace(id='demo',runtime=dict(model=Model(1,1)))
        calls=[]
        def fake_train(ctx,stage,ep,lim,opt):
            calls.append((stage,ep,lim,v.r.batches(stage)))
            opt.state[next(iter(ctx.runtime['model'].parameters()))]['step']=torch.tensor(717*(ep+1))
        def evaluate(ctx,k):return h[1+len(calls)]['val'][k],None
        src=v.r.batches
        with tempfile.TemporaryDirectory() as tmp,patch.object(v,'OUT',Path(tmp)),patch.object(v,'A',a),patch.object(v.r,'batches',src),patch.object(v.r,'optimizer',lambda rt,*_:torch.optim.AdamW(rt['model'].parameters(),lr=.1)),patch.object(v.r,'train_epoch',fake_train),patch.object(v.r,'evaluate',evaluate),patch.object(torch.cuda,'is_available',return_value=True),patch.object(torch.cuda,'is_bf16_supported',return_value=True),patch.object(torch.cuda,'get_device_name',return_value=v.read(a/'probe.json')['gpu']):
            v.run(ctx,h,{})
            self.assertEqual(calls,[('full',0,8,(16,32)),('full',1,8,(16,32))])
            self.assertEqual(v.read(v.OUT/'done.json')['updates'],1434)
            for row in v.read(v.OUT/'comparison.json')['epochs']:
                self.assertEqual(row['macro_acc50'][2],0.)
                for val in row['metrics'].values():
                    self.assertTrue(all(t[2]==0 for t in val.values()))
if __name__=='__main__':unittest.main()

