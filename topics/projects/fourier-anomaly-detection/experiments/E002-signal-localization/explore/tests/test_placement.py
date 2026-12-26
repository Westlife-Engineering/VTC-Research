import math

import numpy as np
import pytest
import torch

from explore import placement as ops
from signalops import relational as rel
from signalops.spectral import Spectral, gauss


def noise(h=93,w=121):
    return torch.rand((3,h,w),generator=torch.Generator().manual_seed(173))


@pytest.mark.parametrize('shape',[(93,121),(112,160),(19,39)])
def test_batch_matches_singles(shape):
    v=noise(*shape)
    maps,diag=ops.compute(list(ops.SPECS),Spectral(v))
    for m,x in maps.items():
        assert x.dtype==torch.float32 and tuple(x.shape)==shape and x.is_contiguous()
        assert torch.isfinite(x).all() and x.min()>=0
        single,_=ops.compute([m],Spectral(v.clone()))
        assert torch.equal(single[m],x),m


def test_true_constant():
    v=torch.zeros(3,93,157)
    v[0].fill_(0.5)
    v[1].fill_(0.25)
    v[2].fill_(1)
    maps,_=ops.compute(list(ops.SPECS),Spectral(v))
    for m,x in maps.items():
        assert not x.any(),(m,float(x.max()))


def test_norm_and_graph_blend():
    q=Spectral(noise())
    a=q.maps({'Q11'})['Q11']
    b=rel.Relational(q,None).maps({'Q19'})['Q19']
    p,_=ops.compute(['FPhaseGraphProduct','FPhaseGraphSum'],q)
    a=a.double()
    b=b.double()
    n=a/a.square().mean().sqrt()
    m=b/b.square().mean().sqrt()
    torch.testing.assert_close(p['FPhaseGraphProduct'].double(),(m*n).sqrt(),atol=1e-6,rtol=1e-6)
    torch.testing.assert_close(p['FPhaseGraphSum'].double(),(m+n)*0.5,atol=1e-6,rtol=1e-6)
    assert (p['FPhaseGraphProduct']<=p['FPhaseGraphSum']+1e-6).all()


def test_permutation_real_complete():
    labels=ops.labels()
    for m,v in labels.items():
        assert v.shape==(16,16) and v[0,0]==-1 and int((v==-1).sum())==1
        for i in range(16):
            for j in range(16):
                assert v[i,j]==v[-i,-j]
    assert np.array_equal(np.sort(labels['FGraphRadial'].ravel()),np.sort(labels['FGraphRandom'].ravel()))
    assert not np.array_equal(labels['FGraphRadial'],labels['FGraphRandom'])
    assert labels['FGraphAngular'][0,2]==0 and labels['FGraphAngular'][4,0]==2
    assert labels['FGraphRadial'][0,1]==0 and labels['FGraphRadial'][0,2]==1


def test_energy_matches_q18_then_blur():
    q=Spectral(noise())
    r=rel._low_rank(q.y)
    signed=ops.low_rank_signed(q.y)
    assert torch.equal(r,signed.abs())
    a,_=ops.compute(['FLREnergy'],q)
    assert torch.equal(a['FLREnergy'],gauss(r.square(),2))
    assert (signed<0).any() and (signed>0).any()


def test_gray_joint_equals_luma():
    q=Spectral(noise()[:1].expand(3,-1,-1).clone())
    maps,_=ops.compute(list(ops.COLORS),q)
    assert not maps['FChromaPhase'].any() and not maps['FChromaRaw'].any()
    true=q.maps({'Q11'})['Q11']
    torch.testing.assert_close(maps['FColorShared'],true,rtol=2e-5,atol=2e-5)
    torch.testing.assert_close(maps['FColorSeparate']*3,true)


@pytest.mark.parametrize('shape',[(39,60),(61,45)])
def test_color_full_fft(shape):
    q=Spectral(noise(*shape))
    maps,_=ops.compute(['FColorShared','FColorSeparate'],q)
    x=torch.stack((q.y,q.rgb[0]-q.rgb[1],q.rgb[2]-q.rgb[1])).numpy().astype(np.float64)
    xp=np.pad(x-x.mean((1,2),keepdims=True),((0,0),(32,32),(32,32)),mode='reflect')
    z=np.fft.fft2(xp,norm='ortho')
    for m in maps:
        d=np.abs(z) if m=='FColorSeparate' else np.linalg.norm(z,axis=0,keepdims=True)
        phase=z/np.maximum(d,1e-6)*(d>1e-6)
        estimate=np.fft.ifft2(phase,norm='ortho').real[:,32:-32,32:-32]
        power=np.sum(estimate**2,axis=0)/(3 if m=='FColorSeparate' else 1)
        oracle=gauss(torch.from_numpy(power).float(),2)
        torch.testing.assert_close(oracle,maps[m],rtol=2e-4,atol=2e-5)


def test_frequency_as_descriptor():
    h,w=112,144
    grid=torch.arange(w).view(1,-1).expand(h,-1)
    v=(0.5+0.25*torch.cos(grid*2*math.pi/8)).expand(3,-1,-1).clone()
    v[:,48:64,64:80]=(0.5+0.25*torch.cos(grid[48:64,64:80]*2*math.pi/4))
    maps,_=ops.compute(list(ops.GRAPHS),Spectral(v))
    assert float(maps['FGraphRadial'][55,71])>1
    assert float(maps['FGraphRGB'].max())<2e-6
    assert float(maps['FGraphAngular'].max())<2e-6
