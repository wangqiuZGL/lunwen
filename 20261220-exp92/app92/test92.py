"""Offline CPU verification only. No optimizer, backward pass or training entry point."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
import unittest
from unittest import mock
from types import SimpleNamespace
import torch
from replay import A,L,C,SP,replay
from data92 import Plan,mask48,box384,key,VAL
from proposal92 import Proposals,loss,match,xy,canvas,overlap
from selector92 import (Ranker,Gate,ranking_loss,snapshot,training_fields,targets,
                        scores,calibrate,switches,predict)
from decision92 import choose,grouped_loss
from measure92 import summarize,oracle,paired_interval
from run92 import macro,verify_baseline
from frozen91 import read_weights,SEEDS
import run92

def mock_features(n=8):
    return dict(layers=[torch.randn(n,576,768) for _ in range(3)],words=torch.randn(n,64,768),
                pad=torch.arange(64)[None].expand(n,-1)>6,wh=torch.tensor([[640,380],[426,640]]*(n//2)),
                base={s:torch.tensor([[.5,.5,.2,.2]]*n) for s in SEEDS},coarse=torch.tensor([[.5,.5,.2,.2]]*n),
                response=torch.rand(n,576))

class Contract(unittest.TestCase):
    def test_no_execution(self):
        import sys
        for cmd in ('probe','propose','select','release'):
            with mock.patch.object(sys,'argv',['run92.py',cmd]),self.assertRaises(ValueError):
                run92.main()

    def test_outcomes(self):
        a=torch.tensor([[.5,.5,.3,.3]]*4)
        alt=torch.tensor([[.2,.2,.1,.1]]*4)
        k=alt[:,None].expand(4,8,4)
        z=torch.zeros(4,8,3)
        z[:2,0,2]=8
        d=dict(gt=torch.stack((alt[0],a[0],alt[0],a[0])),boxes=k,base=a,coarse=a,id=torch.arange(4),
               score=torch.ones(4,8))
        out,index,_=choose(a,k,z,.05)
        self.assertEqual(index.tolist(),[1,1,0,0])
        self.assertTrue(torch.equal(out[2:],a[2:]))
        m,delta=summarize(d,index)
        self.assertEqual([m['fix'],m['harm'],m['gain'],m['final']],[25,25,0,50])
        self.assertEqual(oracle(d)['available'],50)
        self.assertEqual(paired_interval([(d['id'],delta*0)]*3),[0,0])

    def test_groups(self):
        x=torch.ones(2,4)
        valid=x.bool()
        valid[1,0]=False
        a,m=grouped_loss(x,torch.zeros_like(x),valid)
        x[0,1]=-3
        b,_=grouped_loss(x,torch.zeros_like(x),valid)
        self.assertGreater(float(b),float(a))
        self.assertEqual(m.tolist(),[True,False])

    def test_schedules_masks(self):
        for full in (False,True):
            p=Plan(A,L/'20261220-exp92',full)
            allowed=set(p.fit)
            self.assertEqual(len(p.natural('natural')),len(allowed))
            left,right=[{p.rgb[p.rows[j]['image_id']] for j,q,_ in p.natural(part)}
                        for part in ('temp','threshold')]
            self.assertFalse(left&right)
            self.assertEqual((len(left),len(right)),(610,610))
            for e in range(6 if full else 2):
                spec=p.schedule(e)
                self.assertEqual(len(spec),len(p.fit))
                self.assertEqual(spec,p.schedule(e))
                for h in range(0,p.groups*4,4):
                    a,b,c,d=spec[h:h+4]
                    self.assertTrue(all(j in allowed and r in allowed for j,q,r in (a,b,c,d)))
                    self.assertNotEqual(a,b)
                    self.assertNotEqual(c,d)
                    self.assertEqual(key(p.rows[a[0]]),key(p.rows[b[0]]))
                    self.assertEqual(key(p.rows[c[0]]),key(p.rows[d[0]]))
                    self.assertEqual(key(p.rows[c[0]]),key(p.rows[a[2]]))
                    self.assertEqual(key(p.rows[a[0]]),key(p.rows[c[2]]))
                self.assertTrue(all(r<0 for j,q,r in spec[p.groups*4:]))
            for j,q,r in spec[:24]:
                rr=p.targets(j,r)
                self.assertEqual(key(rr[0]),key(p.rows[j]))
                self.assertEqual(key(rr[1]),key(p.rows[r]))
                self.assertLess(float(overlap(box384(rr[0]),box384(rr[1]))),.101)
                for rect in (True,False):
                    self.assertEqual(mask48(rr[0],rect).shape,(48,48))
            with self.assertRaises(ValueError):
                p.natural('testA_refcoco_unc')
            del p

    def test_network(self):
        f=mock_features()
        model=Proposals().eval()
        rank,gate=Ranker().eval(),Gate().eval()
        o=model(f,SEEDS)
        start,span=canvas(f['wh'])
        sides=xy(o['boxes'])
        self.assertTrue((sides[:,:,:2]>=start[:,None]-1e-6).all())
        self.assertTrue((sides[:,:,2:]<=(start+span)[:,None]+1e-6).all())
        self.assertEqual(o['masks'].shape,(8,8,48,48))
        t=dict(gt=o['boxes'][:,1].clone(),boxes=o['boxes'].roll(-1,1),masks=o['masks'].sigmoid().roll(-1,1),
               count=torch.tensor([8,8,8,8,2,1,1,1]),paired=torch.arange(8)<4,
               id=torch.arange(8),row=torch.arange(8),query=torch.zeros(8,dtype=torch.long))
        idx,_=match(o,t)
        self.assertTrue((idx[:,0]==1).all())
        self.assertEqual(int((idx>=0).sum()),37)
        self.assertTrue(torch.isfinite(sum(loss(o,t).values())))
        d=dict(snapshot(f,o,t,84001),**training_fields(o,t))
        self.assertTrue(d['valid'][:4].all())
        z,g=scores(d,rank,gate,'cpu')
        self.assertTrue(torch.isfinite(ranking_loss(z,d,True)))
        params=calibrate({k:v[:4] for k,v in d.items()},{k:v[4:] for k,v in d.items()},rank,gate,'cpu')
        self.assertTrue(0<=params['t']<=1)
        before=switches(d['base'],d['boxes'],z,g,**params)
        d['gt'].zero_()
        zz,gg=scores(d,rank,gate,'cpu')
        self.assertTrue(torch.equal(g,gg) and torch.equal(z,zz))
        def fake(*a): return f
        for method in ('keep','direct','margin','gate'):
            pred=predict(fake,model,rank,gate,params,None,None,None,mode=method)
            if method=='keep':
                self.assertTrue(torch.equal(pred,f['base'][84001]))
            else:
                ref=torch.cat([d['base'][:,None],d['boxes']],1)[torch.arange(8),before[method]]
                self.assertTrue(torch.allclose(pred,ref,atol=1e-6))

    def test_historical_diagnostics(self):
        tab={}
        for k in VAL:
            pack=read_weights(C/('select_'+k+'.pt'))
            cache=pack['cache']
            base=pack['predictions']['edge84001']
            d=dict(gt=cache['target'],coarse=cache['pred'],base=base,boxes=base[:,None].expand(-1,8,-1),
                score=torch.ones(len(base),8),id=cache['row'])
            verify_baseline(SimpleNamespace(old=C),k,84001,d)
            tab[k]=oracle(d)
            self.assertEqual(tab[k]['available'],0.)
        self.assertAlmostEqual(macro(tab)['base'],87.151419,places=5)

    def test_replay(self):
        f=replay()
        o=Proposals().eval()(f,SEEDS)
        self.assertTrue(torch.isfinite(o['features']).all())

if __name__=='__main__':
    torch.manual_seed(92001)
    torch.set_num_threads(3)
    with torch.no_grad(),mock.patch.object(torch.optim.AdamW,'step',side_effect=RuntimeError('training forbidden')):
        unittest.main(verbosity=2)
