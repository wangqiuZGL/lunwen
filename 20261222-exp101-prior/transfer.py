from run import *
from collections import defaultdict
def select():
    p=(cache/'plan.json').read_bytes()
    assert sha(p)=='58b8bcea6e4d131fe91417f2987d1c52411ce219442a54ba619006df07cdf416'
    rows=json.loads(p)['rows']
    index={(r['split'],r['position']):r for r in json.loads((cache/'pairs.json').read_bytes())}
    groups=defaultdict(list)
    for i,r in enumerate(rows):
        a=index[r['split'],r['position']]
        assert a['text']==r['text'] and a['digest']==r['digest'] and (a['iou']>=.5)==r['flag']
        if not r['flag'] and a['peer']:
            assert a['peer']['digest']==a['digest'] and a['peer']['iou']>=.75
            groups[r['image']].append((i,r,a['peer']))
    return groups

@torch.inference_mode()
def transfer():
    torch.set_num_threads(4);torch.set_num_interop_threads(1)
    groups=select()
    print('groups',len(groups),'eligible',sum(map(len,groups.values())))
    m=Model()
    hist={k:load(source/('select_'+k+'.pt')) for k in splits}
    out=cache/'transfer';out.mkdir(exist_ok=True)
    start=time.time()
    for j,(im,items) in enumerate(groups.items()):
        path=out/f'{im}.json'
        if path.exists() and [a['id'] for a in json.loads(path.read_bytes())]==[i for i,_,_ in items]:continue
        x=image_tensor(items[0][1])[None]
        records=[]
        for i,r,b in items:
            def pair(key):
                return torch.stack([hist[u['split']]['cache'][key][u['position']] for u in (r,b)])
            target,wh=pair('target'),pair('wh')
            assert torch.equal(target[0],target[1]) and torch.equal(wh[0],wh[1])
            old=torch.stack([hist[u['split']]['predictions']['edge84001'][u['position']] for u in (r,b)])
            f,s=m.encode(x.expand(2,-1,-1,-1),[r['text'],b['text']],wh)
            w=(s*m.scale).softmax(1)
            coarse,base=m.predict(f,w,wh,s)
            err=max(float((u-v.reshape_as(u)).abs().max()) for u,v in [(s,pair('scores')),(coarse,pair('pred')),(base,old)])
            assert err<.001,(im,i,err)
            def pool(a,b):return (f[a]*w[b,:,None]).sum(0)
            a0,b1=pool(0,0),pool(1,1)
            vec=torch.stack([pool(0,1),pool(1,0),b1,(a0+b1)/2])
            c,final=m.predict(vec[:,None],vec.new_ones(4,1),wh[:1].expand(4,-1),s[:1].expand(4,-1))
            assert torch.allclose(c[2],coarse[1],atol=1e-5)
            gt=(coarse[:1]+target[:1])/2
            c=torch.cat((c,gt))
            final=torch.cat((final,m.edge.refine(gt,wh[:1],s[:1],m.scale,m.bias)))
            names=['weight','feature','both','half','coordinate']
            result=dict(id=i,err=err)
            for prefix,v,ref in [('',final,base),('coarse_',c,coarse)]:
                result[prefix+'base']=float(overlap(ref[:1],target[:1]))
                result.update({prefix+k:float(x) for k,x in zip(names,overlap(v,target[:1]))})
            assert result['base']<.5
            records.append(result)
        tmp=path.with_suffix('.part');tmp.write_text(json.dumps(records));tmp.replace(path)
        if j%20==0:print(j,round(time.time()-start,1))
    print('seconds',time.time()-start)
if __name__=='__main__':transfer()
