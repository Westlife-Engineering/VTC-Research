"""Synthetic test images for the CPU-only AD orientation check."""
import numpy as np
import pytest
from transfer import orientation as o


def test_rotated_brightness_and_unrelated_texture():
    rng=np.random.default_rng(400)
    x=rng.integers(0,100,(2,128,128),dtype=np.uint8)
    y=np.stack([o.transform(2*x[0]+32,g) for g in range(8)])
    actual=list(o.search(x,y))
    assert len(actual)==8
    seen=set()
    for rec,hits in actual:
        assert rec['pairs']==16 and rec['hits']==1
        (i,j,rho),=hits
        assert i==0 and rho==1
        seen.add(j)
        d=o.detail(x[i],o.transform(y[j],rec['g']))
        assert d==dict(gain=2.,offset=32.,gray512=1.,gradient=1.,rms512=0.)
    assert seen==set(range(8))


def test_bound_and_full_search_against_brute_force():
    rng=np.random.default_rng(7)
    a=rng.integers(0,256,(4,128,128),dtype=np.uint8)
    b=np.roll(a,1,axis=0)
    b[1,:,:66]//=2
    b[2,:2]//=2
    b[3]=255-b[3]
    a[3]=b[0]=0
    a[3,0,0]=b[0,0,0]=1
    for report,hits in o.search(a,b):
        y=o.transform(b,report['g'])
        bound=o.upper(o.projection(a),o.projection(y))
        exact=np.array([[o.corr(x,z) for z in y] for x in a])
        assert np.all(bound+o.MARGIN>=exact)
        assert {(i,j) for i,j,_ in hits}==set(zip(*np.nonzero(exact>=o.MIN)))
        assert np.isclose(report['upper_max'],bound.max())


def test_constant_stops_screen():
    with pytest.raises(ValueError,match='constant'):
        o.projection(np.zeros((1,128,128),dtype=np.uint8))
