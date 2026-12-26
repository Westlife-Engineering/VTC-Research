import math
import numpy as np
import torch
import pytest

from signalops.spectral import Spectral
from expansion import bank
from expansion.prepare import cohort


def images(n=4, shape=(37,59), seed=42):
    g = torch.Generator().manual_seed(seed)
    return [Spectral(torch.rand((3,*shape), generator=g)) for _ in range(n)]


def test_seeded_group_order():
    labels = ['other_anomaly']+['tiny','normal']*10+['tiny','normal']
    groups = [str(i) for i in range(len(labels)-2)]+['1','2']
    ids={i:dict(group=g,group_stratum=k,tiny=k=='tiny',role='dev',label=k!='normal')
         for i,(g,k) in enumerate(zip(groups,labels))}
    kept, timed, n = cohort(ids, list(ids))
    assert n == {'normal':8,'tiny':8}
    assert kept == [*range(1,17),21,22] and timed == list(range(1,17))


@pytest.mark.parametrize('k',[3,4,15,16])
def test_cov_mad_against_double(k):
    q, *rs = images(k+1,(7,9))
    arr = np.stack([r.rgb.numpy() for r in rs]).astype(float)
    center = np.median(arr,axis=0)
    scale = np.maximum(np.median(np.abs(arr-center),axis=0)*1.4826,1/255)
    expected = np.linalg.norm((q.rgb.numpy()-center)/scale,axis=0)
    mid,_ = bank.fit('MAD',[r.rgb for r in rs])
    np.testing.assert_allclose(bank.predict('MAD',q,mid)[0],expected,rtol=1e-5,atol=1e-5)
    model,_ = bank.fit('Cov',[r.rgb for r in rs])
    d = bank.predict('Cov',q,model)[0]
    for i in range(7):
        for j in range(9):
            samples = arr[:,:,i,j]
            cov = np.cov(samples.T)
            shrink = 0.75*cov+np.eye(3)*(np.trace(cov)/12+1e-4)
            v = q.rgb[:,i,j].numpy()-samples.mean(0)
            assert math.isclose(float(d[i,j]), v @ np.linalg.solve(shrink,v), rel_tol=1e-5)


def test_pair_identity_and_no_correspondence():
    values = [torch.full((43,19),i/4) for i in range(4)]
    mu = torch.stack(values).mean(0)
    model,meta = bank.fit('Wiener',values)
    assert meta['no_fit'] and meta['corresponding_pairs']==0 and torch.equal(model[0],mu)
    a=images(1,(43,19))[0].y
    model,meta=bank.fit('Wiener',[a]*4)
    assert meta['corresponding_pairs']==meta['possible_pairs']==12 and model[1].all()
    assert (model[0]-a).square().mean().sqrt()<0.002


def test_pair_explicit_directed_fourier():
    x = images(1,(32,32))[0].y
    t = torch.arange(32).float().expand(32,-1)
    values = [x, x+0.03*t.cos(), 1-x, x*0.8]
    model,meta = bank.fit('Wiener',values)
    assert meta['corresponding_pairs']==3
    raw = np.stack([values[i].numpy() for i in [0,1,3]]).astype(float)
    dc = raw.mean((1,2),keepdims=True)
    z = np.fft.fft2(raw-dc,norm='ortho')
    numerator = denominator = 0
    for i in range(3):
        for j in range(3):
            if i==j:
                continue
            numerator += z[i].conj()*z[j]
            denominator += np.abs(z[i])**2 + 1e-4
    pred=np.fft.ifft2(numerator/denominator*z.mean(0),norm='ortho').real+dc.mean()
    np.testing.assert_allclose(model[0],pred,rtol=1e-5,atol=2e-6)


@pytest.mark.parametrize('name',list(bank.SOLVERS))
def test_fit_disjoint_and_finite(name):
    frames=images()
    single=[bank.features(name,q) for q in frames]
    cases=bank.leave_one_out(name,frames,single,list('abcd'))
    assert all(c['top']>=0 and set(c['train'])==set('abcd')-{c['uid']} for c in cases)
    model,_=bank.fit(name,single)
    data,nearest=bank.predict(name,frames[0],model)
    assert data.shape==(37,59) and data.dtype==torch.float32
    assert torch.isfinite(data).all() and data.min()>=0
    if name=='Near':
        assert not data.any()
        assert torch.equal(nearest.flatten(),torch.arange(nearest.numel()))


def test_repeated_bank_does_not_overcount_matches():
    q=images(1)[0]
    for name in bank.SOLVERS:
        model,_=bank.fit(name,[bank.features(name,q)]*4)
        d,ix=bank.predict(name,q,model)
        if name=='Near':
            assert int(ix.max())<ix.numel()
        if name!='Wiener':
            assert float(d.max())<1e-5, name


def test_direction_energy_nonnegative_mass():
    q=images(1)[0]
    d=bank.features('Dir',q)
    scale=bank.features('Scale',q)
    torch.testing.assert_close(d.view(3,6,*q.y.shape).sum(1),scale)
    torch.testing.assert_close(d.sum(0),torch.ones_like(q.y))
    assert not bank.features('Dir',Spectral(torch.ones_like(q.rgb))).any()


@pytest.mark.parametrize('k',[3,4,15,16])
def test_mixed_support_exact_fallback(k):
    g = torch.Generator().manual_seed(42)
    for mixed in (False, True):
        v = torch.rand((k,67,117),generator=g)*0.001 + 0.45
        if mixed:
            v[:,:32,:32] = torch.rand((32,32),generator=g)
        y,_ = bank.fit('Y',list(v))
        p,ps = bank.fit('Pair',list(v))
        w,ws = bank.fit('Wiener',list(v))
        assert ps['support_sha256'] == ws['support_sha256'] and ps['pair_sha256'] == ws['pair_sha256']
        assert torch.equal(p[1],w[1]) and bool(p[1].any())==mixed and not p[1].all()
        for a,mask in (p,w):
            assert torch.equal(a[~mask],y[0][~mask])
