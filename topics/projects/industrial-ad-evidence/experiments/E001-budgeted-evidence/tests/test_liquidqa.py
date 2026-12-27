"""Synthetic NP01 controls independent of MMAD labels."""
def test_same_anchor():
    from liquidqa.protocol import formats
    import torch
    ids=torch.arange(196)
    yx=torch.stack([ids//14,ids%14],dim=-1).half()
    rows={k:(v,i) for k,v,i in formats(yx)}
    (h,a),(v,b)=rows['horizontal'],rows['vertical']
    assert torch.equal(a,b) and len(a)==98
    assert torch.equal(h[:,0],yx[a,0]) and torch.equal(v[:,1],yx[b,1])
    assert torch.all((h[:,1]-yx[a,1]).abs()==.5) and torch.all((v[:,0]-yx[b,0]).abs()==.5)
    assert torch.equal(h,rows['left'][0])
    t,ix=rows['top']
    remap=b-14*(b%2)
    assert not torch.equal(t,v) and torch.equal(t[torch.searchsorted(ix,remap)],v)
    assert torch.equal(t.mean(0),h.mean(0))

def test_output():
    from liquidqa.measure import parse
    def a(t,x):
        return dict(raw=t,tokens=[1],scores=[x,0,1,2,3])
    s=parse([a('Yes.',-10),a('Yes',.1),a('no',0),a('full.',2)])
    assert s['direction']=='both' and s['free']=='full' and s['diff']==-10.1 and s['valid']==3
    s=parse([a('yes it is',10),a('No',-10),a('No',0),a('High',1)])
    assert s['direction']=='invalid' and s['free']=='high'

def test_ties_and_matching():
    from liquidqa.measure import levels,pairs
    r=[dict(icon=c,fill=k,body=[n,2,3]) for c in 'BOC' for k,n in [('high',1),('low',1),('low',5)]]
    s=pairs(r)
    assert len(s['all'])==18 and len(s['same'])==6 and len(s['near'])==3
    assert not set(s['near']) & set(s['far'])
    assert levels([0]*9,s['near'])==dict(pairs=3,wins=0,ties=3,auc=.5)

def test_obscured_area():
    from PIL import Image
    import numpy as np
    from liquidqa.occlude import REGIONS,transform
    blank=Image.new('RGB',(800,1600))
    m={k:np.asarray(transform(blank,k))[:,:,0]>0 for k in REGIONS}
    assert not m['base'].any() and not (m['neck'] & m['sticker']).any()
    assert m['neck'].sum()==m['sticker'].sum()==320*384
