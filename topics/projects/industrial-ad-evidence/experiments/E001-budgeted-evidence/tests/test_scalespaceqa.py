import torch
from scalespaceqa.grid import blocks,pool,position,SIDES,PLANS


def test_spans():
    assert len(PLANS)==10
    for side in SIDES:
        d=side//196
        n=7*d
        grid=blocks(side,"cpu")
        assert torch.equal(grid.flatten().sort().values,torch.arange(n*n))
        v=torch.arange(n*n).view(-1,1).half()
        out=pool(v,side)
        for i,row in enumerate(grid):
            y,x=divmod(i,7)
            expect=[(y*d+a)*n+x*d+b for a in range(d) for b in range(d)]
            assert expect==row.tolist()
            assert out[i].item()==sum(expect)/len(expect)
        a=torch.arange(n*n)
        s=torch.stack((torch.zeros_like(a),a//n,a%n))+2
        p=torch.cat((torch.arange(2).expand(3,-1),s,(torch.arange(4)+2+n).expand(3,-1)),dim=1)
        pos=position(dict(pos=p[:,None],n=n*n,prefix=2),grid[:,0],side)
        assert pos.shape==(3,55) and pos[:,50].tolist()==[2,2+6*d,2+6*d]
        assert pos[:,51].tolist()==[2+n]*3


def test_ratio():
    from scalespaceqa.ratio import ratio
    v=torch.arange(784).view(-1,1).half()
    m,ix=ratio(v)
    assert torch.equal(ix,v.view(28,28)[::2,::2].flatten().long())
    assert m.shape==(196,1) and torch.equal(m[:,0],ix.float()+14.5)
    assert torch.equal(pool(m,392),pool(v,784))


def test_lift():
    from reallocateqa.measure import pooling
    from scalespaceqa.zoom import lift
    z=dict(hot=[48,42,6,13],cold=[20,34,41,47],
           coarse=[[0,1,7,8],[2,3,9,10],[14,15,21,22],[16,17,23,24]])
    v=torch.arange(784).view(-1,1).half()
    for region in ("hot","cold"):
        data,ix,area=pooling(v,lift(z,region))
        assert ix.tolist()==sorted(ix.tolist())
        assert [(area==k).sum().item() for k in (1,4,16)]==[64,116,16]
        actual={int(k//112*7+(k%28)//4) for k in ix[area==1]}
        assert actual==set(z[region])
        assert torch.equal(data[0][area==1],v[ix[area==1]])
        assert not (data[0][area==1]==data[1][area==1]).any()
