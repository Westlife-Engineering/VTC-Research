def test_rows():
    from trayread.design import format_rows,MODES
    import torch
    board=torch.arange(240).reshape(12,20)
    v=board.reshape(3,4,5,4).permute(0,2,1,3).reshape(15,16,1).float()
    for n in (240,60):
        expected=board if n==240 else board.reshape(6,2,10,2).float().mean((1,3))
        y,ix=format_rows(v,'raster',n)
        assert torch.equal(y.view_as(expected),expected)
        stride=2 if n==60 else 1
        assert torch.equal(ix,board[::stride,::stride].flatten())
        for m in MODES[1:]:
            z,j=format_rows(v,m,n)
            assert torch.equal(z.sort(dim=0).values,y)
            tiles=z.reshape(15,-1)
            if m=='reverse':tiles=tiles.flip(0)
            assert torch.equal(tiles.reshape(3,5,4 if n==240 else 2,-1).transpose(1,2).reshape_as(expected),expected)
            if m=='grouped':assert torch.equal(z[j.argsort()],y)
            else:assert torch.all(j[1:]>j[:-1])

def test_parse():
    from trayread.measure import parse,stats,compare
    from targetpoint.local_measure import target
    t=target(6,14)
    a=dict(raw=' '.join(map(str,t)),stop='eos')
    assert parse(a)==t and stats(t,[6,14])['all15']
    b=dict(a,raw=a['raw'].replace(' ',', '))
    assert parse(b) is None and parse(b,True)==t
    for u in (dict(a,stop='cap'),dict(a,raw=a['raw']+' 1'),dict(a,raw=a['raw'][:-2]),
              dict(a,raw='x '+a['raw']),dict(a,raw='1'+a['raw'])):
        assert parse(u) is None and parse(u,True) is None
    z=compare(t,t[::-1])
    assert z['followed_exact']==1 and z['same_exact']==0 and z['followed_target']==2
    t[0]=0
    y=stats(t,[6,14])
    assert y['both'] and not y['unique']
