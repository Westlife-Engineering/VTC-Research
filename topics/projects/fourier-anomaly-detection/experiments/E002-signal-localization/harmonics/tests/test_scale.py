from hashlib import sha256

import numpy as np
import pytest
import torch
from scipy.spatial.distance import cdist

from expansion import bank
from harmonics import scale
from signalops.spectral import Spectral


@pytest.fixture(scope='module',autouse=True)
def single_thread():
    n = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(n)


def fixture():
    g = torch.Generator().manual_seed(343)
    imgs = [Spectral(torch.rand((3,19,39),generator=g)) for _ in range(17)]
    refs = [scale.features(a) for a in imgs[:16]]
    return imgs[-1],refs,scale.distances(refs)


@pytest.mark.parametrize('omit',[None,0,7,15])
def test_fp64_oracle_and_same_winner(omit):
    q,refs,table = fixture()
    model = scale.fit(refs,table,omit)
    ref = [r.numpy().reshape(-1,10) for i,r in enumerate(refs) if i!=omit]
    expected = np.stack([np.median([cdist(r,t).min(1) for j,t in enumerate(ref) if j!=i],axis=0)
                         for i,r in enumerate(ref)]).reshape(len(ref),2,3)
    np.testing.assert_allclose(model[1],expected,rtol=2e-6,atol=1e-7)
    nearest = cdist(scale.features(q).view(-1,10),np.vstack(ref))
    d,k = nearest.min(1),nearest.argmin(1)
    s = expected.ravel()[k]
    roll = np.roll(expected,(1,1),axis=(1,2)).ravel()[k]
    maps,diag = scale.compute(scale.NAMES,q,model)
    assert diag['nearest_sha256']==sha256(k.astype('<i4').tobytes()).hexdigest()
    near,_ = bank.predict('Near',q,(model[0],))
    np.testing.assert_allclose(near[::16,::16].flatten(),d,rtol=2e-6)
    post = np.roll(s.reshape(2,3),(1,1),axis=(0,1)).ravel()
    assert np.array_equal(np.sort(post),np.sort(s)) and not np.array_equal(roll,post)
    for name,expected in zip(scale.NAMES,[d/(d+s),d/(d+roll),s,expected.max()-s,d/(d+post)],strict=True):
        solo,empty = scale.compute([name],q,model,audit=False)
        assert torch.equal(maps[name],solo[name]) and not empty and maps[name].is_contiguous()
        np.testing.assert_allclose(maps[name][::16,::16].flatten(),expected,rtol=3e-6,atol=1e-7)
    if omit is not None:
        data = [r for i,r in enumerate(refs) if i!=omit]
        direct = scale.fit(data,scale.distances(data))
        assert all(torch.equal(a,b) for a,b in zip(model,direct,strict=True))


def test_tie_saturation_and_zero():
    q = Spectral(torch.ones((3,21,17)))
    refs = [scale.features(q)]*16
    model = scale.fit(refs,scale.distances(refs))
    out,diag = scale.compute(scale.NAMES,q,model)
    assert all(not v.any() for v in out.values())
    assert diag['both_zero']==4 and diag['saturation']==0 and diag['corr'] is None
    assert diag['nearest_sha256']==sha256(bytes(16)).hexdigest()
    unlike = Spectral(torch.zeros_like(q.rgb))
    out,diag = scale.compute(scale.NAMES,unlike,model)
    assert out['K16NearScale'].eq(1).all() and diag['saturation']==4
    assert not out['K16NearScaleOnly'].any()


def test_fp32_denominator_floor_and_rounding():
    d = torch.tensor([0.,5e-7,1.,1.])
    s = torch.tensor([0.,0.,1e-9,1.])
    assert torch.equal(scale.normalize(d,s),torch.tensor([0.,.5,1.,.5]))
    info = scale.diagnostics(d,s,s.roll(1),torch.arange(4))
    assert info['saturation']==1 and info['rounding_rate']==.25 and info['floor_rate']==.5
    assert info['norm_top_weak_scale']==1 and info['norm_top_sat']==1
