"""Synthetic, single-thread CPU checks of fixed-winner block readouts."""
import hashlib
import json

import numpy as np
import pytest
import torch

from expansion import bank
from harmonics import blocks as hb
from signalops.spectral import Spectral


NAMES = ['K16Bis','K16BisPermute','K16BisPhase','K16BisMagnitude','K16BisValid']


@pytest.fixture(scope='module',autouse=True)
def _threads():
    n = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(n)


def _image(a):
    rgb = np.stack([a,a,a]) if a.ndim==2 else a
    return Spectral(torch.tensor(rgb,dtype=torch.float32,device='cpu'))


def _numpy_features(image):
    """Independent padding, gradients, bins, double precision full DFT and frequency enumeration."""
    rgb = image.rgb.numpy().astype(np.float64)
    _, h, w = rgb.shape
    rgb = np.pad(rgb,((0,0),(0,(-h)%16),(0,(-w)%16)),mode='reflect')
    y = np.einsum('c,chw->hw',[.299,.587,.114],rgb)
    p = np.pad(y,1,mode='reflect')
    gx = sum(weight*(p[i:i+len(y),2:]-p[i:i+len(y),:-2]) for i,weight in enumerate((1,2,1)))
    gy = sum(weight*(p[2:,i:i+y.shape[1]]-p[:-2,i:i+y.shape[1]]) for i,weight in enumerate((1,2,1)))
    theta = np.mod(np.arctan2(gy,gx),np.pi)
    direction = np.floor((theta+np.pi/8)/(np.pi/4)).astype(int)%4
    power = gx**2+gy**2
    freq = sorted({(i,j) for i in range(-3,4) for j in range(-3,4) if (j,i) > (0,0)})
    descriptors, coeff = [], []
    for i in range(0,h,16):
        for j in range(0,w,16):
            reg = np.s_[i:i+16,j:j+16]
            x = rgb[:,reg[0],reg[1]].reshape(3,-1)
            histogram = np.bincount(direction[reg].ravel(),power[reg].ravel(),minlength=4)
            if histogram.sum():
                histogram /= histogram.sum()
            descriptors.append(np.r_[x.mean(1),x.std(1),histogram])
            z = np.fft.fft2(y[reg]-y[reg].mean(),norm='ortho')
            coeff.append([[z[s*u,s*v] for u,v in freq] for s in (1,2)])
    return np.array(descriptors), np.array(coeff)


def _oracle(q,refs):
    desc,z = _numpy_features(q)
    data = [_numpy_features(r) for r in refs]
    bank_desc,bank_z = [np.concatenate(values) for values in zip(*data)]
    distances = np.linalg.norm(desc[:,None]-bank_desc[None],axis=-1)
    idx = distances.argmin(1)
    ref = bank_z[idx]

    def representation(x):
        valid = np.abs(x)>1e-6
        u = np.where(valid,np.exp(1j*np.angle(x)),0)
        regular = u[:,0]**2 * u[:,1].conj()
        permutation = u[:,0]**2 * u[:,1,[(i+1)%24 for i in range(24)]].conj()
        return regular, permutation, u, np.abs(x), valid.all(1).astype(float)

    h,w = q.rgb.shape[1:]
    maps = {}
    for m,x,r in zip(NAMES,representation(z),representation(ref),strict=True):
        score = np.sqrt(np.square(np.abs(x-r)).reshape(len(z),-1).mean(1))
        filled = np.kron(score.reshape((h+15)//16,-1),np.ones((16,16)))
        maps[m] = filled[:h,:w]
    return maps,idx,distances.min(1)


def test_specs_and_frequencies():
    assert list(hb.SPECS) == NAMES
    assert set(hb.SPECS['K16Bis']['controls']) == {'K16Near',*NAMES[1:]}
    assert all(spec['k']==16 for spec in hb.SPECS.values())
    json.dumps(hb.SPECS,allow_nan=False)
    freq = set(hb.FREQUENCIES)
    assert len(freq)==24 and freq.isdisjoint({(-a,-b) for a,b in freq})
    assert len(freq & {(2*a,2*b) for a,b in freq}) == 4


@pytest.mark.parametrize('shape',[(1,1),(1,31),(5,7),(16,16),(39,52),(48,96)])
def test_fft_against_full_spectrum(shape):
    q = _image(np.random.default_rng(9).random((3,*shape)))
    hw, desc, z = hb.prepare(q)
    assert tuple(hw.tolist())==shape and hw.dtype==torch.int64
    assert desc.dtype==torch.float32 and z.dtype==torch.complex64
    _,coeff = _numpy_features(q)
    np.testing.assert_allclose(z.numpy(),coeff,atol=1.5e-6,rtol=3e-6)


@pytest.mark.parametrize('k',[15,16])
def test_exhaustive_match_and_all_five_readouts(k):
    rng = np.random.default_rng(348)
    q,*refs = [_image(rng.random((3,39,52))) for _ in range(k+1)]
    features = [hb.prepare(r) for r in refs]
    packed = hb.fit(features)
    reference,raw = hb.compute(NAMES,q,features)
    frozen,info = hb.compute(NAMES,q,packed)
    assert packed.count==k and raw==info and all(torch.equal(reference[m],frozen[m]) for m in NAMES)
    expected,idx,distances = _oracle(q,refs)
    maps,d = hb.compute(NAMES,q,features)
    assert list(maps)==NAMES and d['references']==k and d['windows']==12
    assert d['nearest_sha256']==hashlib.sha256(idx.astype('<i4').tobytes()).hexdigest()
    assert d['match_mean']==pytest.approx(distances.mean(),abs=1e-6)
    assert d['query_edge_windows']==10 and d['query_reflected_windows']==6
    assert d['query_valid_operands']==d['operands']==12*48
    assert d['true_common_pairs']==d['permute_common_pairs']==12*24
    json.dumps(d,allow_nan=False)
    for m,v in maps.items():
        assert v.is_contiguous() and v.dtype==torch.float32 and torch.isfinite(v).all() and v.min()>=0
        np.testing.assert_allclose(v.numpy(),expected[m],atol=5e-6,rtol=1e-5)
    near,_ = bank.fit('Near',[bank.features('Near',r) for r in refs])
    _,winner = bank.predict('Near',q,near)
    np.testing.assert_array_equal(winner.numpy().ravel(),idx)
    for m in NAMES:
        single, basic = hb.compute([m],Spectral(q.rgb.clone()),features,audit=False)
        assert torch.equal(single[m],maps[m])
        assert basic==dict(nominal_k=16,references=k,windows=12)
    reverse,diagnostics = hb.compute(NAMES[::-1],q,features)
    assert diagnostics==d and all(torch.equal(reverse[m],maps[m]) for m in NAMES)


@pytest.mark.parametrize('value',[0.,.314159])
def test_constant_all_ties(value):
    q = _image(np.full((19,33),value))
    maps,d = hb.compute(NAMES,q,[hb.prepare(q)]*16)
    assert all(not v.any() for v in maps.values())
    assert d['exact_windows']==d['query_inactive_windows']==d['windows']==6
    assert d['distinct_matches']==d['distinct_references']==1
    assert d['nearest_sha256']==hashlib.sha256(bytes(6*4)).hexdigest()
    assert d['true_common_pairs']==d['true_xor_pairs']==d['query_valid_operands']==0
    assert d['K16Bis_top_query_reflected_fraction']==pytest.approx(4/6)


def test_cyclic_translation_breaks_the_wrong_harmonic_pair():
    impulse = np.zeros((16,16))
    impulse[3,4] = 1
    q = _image(impulse)
    ref = _image(np.roll(impulse,(1,3),axis=(0,1)))
    maps,d = hb.compute(NAMES,q,[hb.prepare(ref)]*16)
    assert d['true_common_pairs']==24 and d['true_xor_pairs']==0
    assert maps['K16Bis'].max()<1e-6
    assert maps['K16BisPermute'].min()>.5 and maps['K16BisPhase'].min()>.5
    assert maps['K16BisMagnitude'].max()<1e-6 and not maps['K16BisValid'].any()


def test_equal_magnitudes_changed_phase():
    rng = np.random.default_rng(52)
    z = np.fft.fft2(rng.random((16,16)),norm='ortho')
    altered = z.copy()
    altered[2,4] *= -1
    altered[-2,-4] *= -1
    def inverse(spectrum):
        return _image(.5+.35*(np.fft.ifft2(spectrum,norm='ortho').real-.5))
    maps,d = hb.compute(NAMES,inverse(z),[hb.prepare(inverse(altered))]*16)
    assert maps['K16BisMagnitude'].max()<1e-6 and not maps['K16BisValid'].any()
    assert d['true_common_pairs']==24
    # Only (1,2) has (2,4) as its second operand. (2,4) is outside the base set.
    assert float(maps['K16Bis'][0,0])==pytest.approx(2/np.sqrt(24),abs=2e-6)
    assert float(maps['K16BisPhase'][0,0])==pytest.approx(2/np.sqrt(48),abs=2e-6)


def test_one_ulp_amplitude_step_can_mimic_a_phase_response():
    t = torch.tensor(1e-6,dtype=torch.float32)
    a = torch.ones(1,2,24,dtype=torch.complex64)
    a[:,1,0] = t
    b = a.clone()
    b[:,1,0] = torch.nextafter(t,torch.tensor(float('inf')))
    score,x,y = hb._read(NAMES,a,b)
    d = hb._diagnostics(score,x,y,torch.zeros(1,1),torch.zeros(1,1,dtype=torch.int32),(16,16),16)
    assert d['true_xor_pairs']==1 and d['true_common_pairs']==23
    assert d['query_near_eps']==d['matched_near_eps']==1
    assert d['K16Bis_top_mse']==pytest.approx(d['K16Bis_top_true_xor_fraction'],abs=1e-7)
    assert float(score['K16BisMagnitude'])<1e-12
    assert score['K16BisValid'].item()==pytest.approx(1/np.sqrt(24))
    torch.testing.assert_close(score['K16Bis'],score['K16BisValid'],atol=1e-7,rtol=0)


def test_fractional_ties_and_empty_support():
    np.testing.assert_allclose(hb._top(np.array([9.,7.,7.]+[0.]*147)),[2/3,1/6,1/6]+[0.]*147)
    np.testing.assert_allclose(hb._top(np.zeros(49)),np.full(49,1/49))
    a = torch.ones(1,2,24,dtype=torch.complex64)
    b = a.clone()
    a[:,0,0], b[:,1,0] = 0,0
    scores,_,_ = hb._read(NAMES,a,b)
    assert scores['K16BisValid']==scores['K16Bis']==0
    assert scores['K16BisPhase']>0 and scores['K16BisPermute']>0


def test_bad_shapes_and_names():
    q = _image(np.zeros((16,16)))
    ref = hb.prepare(q)
    for names in ([],['X'],['K16Bis']*2):
        with pytest.raises(ValueError,match='readouts'):
            hb.compute(names,q,[ref]*16)
    for k in (0,1,14,17):
        with pytest.raises(ValueError,match='references'):
            hb.compute(NAMES,q,[ref]*k)
    for bad in ((ref[0]+1,*ref[1:]),ref[:2],(*ref[:2],ref[2].cdouble())):
        with pytest.raises(ValueError,match='reference'):
            hb.compute(NAMES,q,[bad]+[ref]*15)
    with pytest.raises(ValueError,match='FP32'):
        hb.prepare(Spectral(q.rgb.double()))
