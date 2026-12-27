"""ON. Artificial fixtures for the swap scheme, answer parsing and directional scoring."""
from collections import Counter
import numpy as np
from PIL import Image
from temporalqa.design import STATES,answer,orders,mean_frames,pixel_digest
from temporalqa.measure import swaps,paired_summary,parse,extract,ordinary

def test_frames():
    rows=list(orders())
    assert len(set(tuple(r['states']) for r in rows))==8
    assert all(Counter(r['states'][i] for r in rows)==Counter({k:2 for k in STATES}) for i in range(4))
    images=[Image.new('RGB',(3,4),(i,i,i)) for i in (253,254,0,2)]
    a=mean_frames(images)
    assert [i.getpixel((0,0))[0] for i in a]==[254,254,1,1]
    assert pixel_digest(a)==pixel_digest(mean_frames([images[i^1] for i in range(4)]))
    assert pixel_digest(a)!=pixel_digest(mean_frames([images[i^2] for i in range(4)]))

def test_parse():
    assert parse(dict(raw='Yes',stop='cap'),0)==-1
    assert parse(dict(raw=' Yes. ',stop='eos'),1)==-1
    assert parse(dict(raw=' Yes. ',stop='eos'),0,True)==1
    assert parse(dict(raw='No',stop='eos'),0)==0
    assert parse(dict(raw='1.',stop='eos'),2,True)==-1
    assert parse(dict(raw='0',stop='eos'),2)==0
    z=extract([[dict(raw=x,stop='eos',scores=[2,1,3,2,1]) for x in ('Yes','No','1')]],[[1,0,1]])
    assert z['margin'].tolist()==[[1,1]]
    assert ordinary([z])['three']==1

def test_exchanges():
    for solution in ('perfect','fixed','prompt'):
        d={}
        for r in orders():
            g=np.asarray([answer(x) for x in r['states']])
            p=g if solution=='perfect' else np.ones_like(g)
            m=2*p[:,:2]-1
            if solution=='prompt':
                m=m+2*r['within']+4*r['outer']
            d[r['inner'],r['outer'],r['within']]=dict(pred=p,gold=g,margin=m)
        for kind in ('within','across'):
            s=paired_summary([r for r in swaps(d) if r['kind']==kind])
            assert s['exchanges']==8 and s['sites']==16 and s['steady_switched']==0
            if solution=='perfect':
                assert s['all_four']==s['diff_win']==s['both_positive']==8
                assert s['both']==s['positive']==s['count_both']==16 and s['mean']==2
            else:
                assert s['both']==s['both_positive']==0 and s['diff_tie']==8
                assert s['mean']==0 and s['positive']==(0 if solution=='fixed' else 8)

def test_layout():
    import torch
    from temporalqa.layout import VARIANTS,layout
    n=196
    # The first image row is position 3. There are three trailing nonvisual rows.
    loc=3+198*torch.arange(4)[:,None]+torch.arange(n)[None,:]
    size=int(loc[-1,-1])+4
    pos=torch.arange(size)[None,None,:].expand(3,1,-1).clone()
    for i,row in enumerate(loc):
        g=torch.arange(n)
        pos[:,0,row]=3+16*i+torch.stack([g*0,g//14,g%14])
        pos[:,0,row[-1]+1:row[-1]+3]=3+16*i+14+torch.arange(2)
    pos[:,:, -1]=67
    t=dict(ids=torch.zeros(1,size,dtype=torch.long),pos=pos,loc=loc.flatten())
    for ix in (torch.arange(n*4),torch.arange(n*4)[::2]):
        for name,(binding,axes,late) in VARIANTS.items():
            idx,p,v,b=layout(t,name,ix)
            assert torch.equal(idx[v],t['loc'][ix])
            assert b.sum()==6*(binding=='blank')
            assert len(idx)==len(ix)+6+6*(binding!='none')
            assert (p[:,0,-1]==(67 if late else 19)).all()
            assert (p[0,0,v]==3+(1 if axes in ('v','s') else 16)*(ix//196)).all()
            assert (p[1,0,v]==3+ix%196//14+(0 if axes in ('v','t') else 16)*(ix//196)).all()
            if binding=='stack':assert (idx[3:3+len(ix)]==idx[v]).all()
            if name=='images':assert torch.equal(p,pos[:,:,idx])
