from itertools import product
import torch
from normqa.axes import geometry,length,displaced
from normqa.score import effects,summary,switch,M,B,U,V

def test_geometry():
    rng=torch.Generator().manual_seed(42)
    x=torch.randn(49,16,generator=rng).half()
    y=torch.randn(49,16,generator=rng).half()
    v,s=geometry(x,y)
    assert torch.equal(v['b_double'],2*y)
    ind=displaced('cpu')
    assert all(j==((i//7-3)%7)*7+(i%7-3)%7 for i,j in enumerate(ind.tolist()))
    for k,a,b in [('m',x,y),('b',y,x)]:
        suffix='_b' if k=='m' else '_m'
        u=v[k+'_len'+suffix];w=v[k+'_wrong'+suffix];g=v[k+'_global'+suffix]
        for z in [u,w,g]:
            torch.testing.assert_close(z.float()/length(z),a.float()/length(a),rtol=.001,atol=1e-6)
            assert abs(float(z.float().norm()/b.float().norm())-1)<.001
        torch.testing.assert_close(length(u),length(b),rtol=.001,atol=0)
        torch.testing.assert_close(length(w),length(b)[ind],rtol=.001,atol=0)
        assert (length(g)/length(a)).std()<.001

def test_scaled():
    x=torch.randint(1,20,(49,5)).half()
    v,_=geometry(x,x/2)
    assert torch.equal(v[M],v['b_global_m']) and torch.equal(v[B],v[U])
    assert torch.equal(v[V],v['b_double'])

def test_paired():
    for values in product('ABC',repeat=4):
        z={k:dict(resp=t,margin=float(ord(t)-66),hit=int(t=='A')) for k,t in zip((M,B,U,V),values)}
        r=effects(z)
        assert r['dir_hit']+r['len_hit']==z[B]['hit']-z[M]['hit']
        assert r['follow_dir']+r['follow_len']<=2*r['diff']
        if values[0]==values[2] and values[1]==values[3]:
            assert r['len_abs']==0 and r['dir_abs']==abs(z[B]['margin']-z[M]['margin'])
        if values[0]==values[3] and values[1]==values[2]:
            assert r['dir_abs']==0 and r['len_abs']==abs(z[B]['margin']-z[M]['margin'])

def test_pair_units():
    rows=[]
    for p,x,y in [(0,1,0),(0,0,1),(1,0,1)]:
        rows.append(dict(id=p,by={a:dict(resp=v,hit=v,margin=v,tie=0,strict=v,limit=0,valid=1)
                                  for a,v in [(M,x),(B,y)]}))
    assert summary(rows,B)['complete']==1 and summary(rows,B)['macro']==.75
    d=switch(rows,M,B)
    assert d['mixed']==1 and d['gain']==2 and d['loss']==1 and d['plus']==1
