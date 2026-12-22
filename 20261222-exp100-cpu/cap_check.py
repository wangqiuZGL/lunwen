"""Reconstruct margins at the hard intervention cap without a model forward pass."""
from intervention import *
def main():
    torch.set_num_threads(1)
    c=Corpus(SimpleNamespace(assets=APP,indices=R/'20261220-exp92'))
    report=read(D/'intervention.json')
    items=select(c)
    out=[]
    for group,(t,changes) in enumerate(items):
        for i,step,ctrl in changes:
            j,q=t['pairs'][i]
            k=key(c.train[j])
            margin=[]
            for a,b in c.links['pilot'][t['id']]:
                if k not in (a,b):continue
                other=b if k==a else a
                mask=F.avg_pool2d(mask56(c.train[c.alias[other][0][0]])[None,None],2).flatten()
                diff=t['mask'][i]-mask
                pos,neg=diff.relu(),(-diff).relu()
                if min(pos.sum(),neg.sum())<=.05:continue
                v=pos/pos.sum()-neg/neg.sum()
                margin.append((float(v@t['z'][i]),float(v@(t['z'][i]+step))))
            old,new=min(margin)
            assert new>old and abs(float(step.norm()-ctrl.norm()))<.00005
            tr=report['traces'][len(out)]
            assert tr['group']==group and abs(tr['max_step']-float(step.abs().max()))<1.e-6
            out.append(dict(before=old,after=new,capped=tr['max_step']>=1.99999,control_exceeds=tr['max_ctrl']>2.00001))
    result=dict(rows=len(out),capped=sum(t['capped'] for t in out),control_exceeds=sum(t['control_exceeds'] for t in out),
            reached=sum(t['after']>=.99999 for t in out),
            capped_reached=sum(t['after']>=.99999 and t['capped'] for t in out))
    print(result)
    result['data']=out
    (D/'cap_check.json').write_text(json.dumps(result,indent=2)+'\n')
if __name__=='__main__':main()
