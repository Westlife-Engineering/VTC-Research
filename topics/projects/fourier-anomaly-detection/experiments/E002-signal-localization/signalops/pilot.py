"""Synthetic and reconstruction trials run in a dedicated GPU process."""
import numpy as np
import torch
from PIL import Image
from .windows import ALL, gpu_ap, gpu_select, cpu_select, to_native
from .frontend import frame, reference, decoded, responses
from .provenance import ROOT, read, write
from .spectral import _dct_power, _haar, Spectral
from .relational import _register, block_descriptors
from .catalog import suite


def naive_ap(scores,truth):
    x=scores.flatten()
    y=truth.flatten()
    _,key=np.unique(-x,return_inverse=True)
    p=np.bincount(key,weights=y)
    return float(((p.cumsum()/np.bincount(key).cumsum())*p).sum()/p.sum())


def test_windows():
    rng=np.random.default_rng(42)
    cases=[]
    for h,w in [(61,113),(79,527),(1056,4224),(2048,2448),(1024,1024),(257,256)]:
        base=rng.integers(0,32,(h,w),dtype=np.int32).astype('f4')
        if h<100:
            base[:]=1.
        x=torch.tensor(base,device='cuda')
        got,packed=gpu_select(x,'probe',w,h,ALL,True)
        check=cpu_select(base,'probe',ALL)
        assert got['windows']==check,(h,w,got['windows'],check)
        assert got['empty']==bool(base.min()==base.max())
        r2=gpu_select(x,'probe',w,h,ALL)[0]
        assert r2==got
        cases.append([h,w])
    for h,w,oh,ow in [(67,51,191,212),(31,41,103,83),(93,118,61,55),(1,1,13,31),(78,129,78,129)]:
        orig=torch.rand(3,h,w,device='cuda')
        out=to_native(orig,oh,ow)
        ref=torch.nn.functional.interpolate(orig[:,None].cpu().double(),(oh,ow),mode='bilinear',align_corners=False)[:,0]
        err=float((out.cpu()-ref).abs().max())
        assert err<3e-6,err
        for i in range(3):
            assert torch.equal(out[i],to_native(orig[i],oh,ow))
        constant=to_native(torch.full_like(orig,.12345678),oh,ow)
        assert float(constant.min())==float(constant.max())
    values=[]
    for i,n in enumerate([31,100,1048578,2000321]):
        raw=(rng.integers(0,7,n) if i%2 else rng.random(n)).astype('f4')
        raw[:4]=[0.,-0.,3.45,1e-21]
        mask=rng.random(n)<.23
        raw[0]=raw[-1]
        mask[0]=True
        packed=(torch.from_numpy(raw).cuda().view(torch.int32)<<1) | torch.from_numpy(mask).cuda().int()
        exact=naive_ap(raw,mask)
        actual=gpu_ap(packed,int(mask.sum()))
        assert abs(exact-actual)<1e-12,(exact,actual)
        values.append([n,exact,actual])
    return dict(window_shapes=cases,ap=values)


def test_signal():
    dev='cuda'
    shape=(141,227)
    h,w=shape
    torch.manual_seed(123)
    x=torch.rand(h,w,device=dev)
    y=torch.roll(x,(3,-4),(0,1))
    reg=_register(y,x)
    assert (reg['dy'],reg['dx'])==(3,-4) and not reg['failed']
    z=Spectral(torch.zeros(3,h,w,device=dev))
    zz=z.maps(set(suite('P1','M')))
    assert all(int(torch.count_nonzero(v))==0 for v in zz.values())
    plateau=torch.full((3,80,80),.8,device=dev)
    plateau[:,0,0]=0
    flat=Spectral(plateau)
    assert int(torch.count_nonzero(block_descriptors(flat)[2,2,6:]))==0
    assert int(torch.count_nonzero(flat.maps({'Q03'})['Q03'][16:48,16:48]))==0
    impulse=torch.zeros(3,h,w,device=dev)
    impulse[:,0,w-1]=1
    q=Spectral(impulse)
    assert q.q04().argmax()==w-1
    for key in ['Q04','Q08','Q13','Q14','Q15','Q24']:
        val=q.maps({key})[key]
        assert val.shape==shape and torch.isfinite(val).all()
    x0=Spectral(x.expand(3,-1,-1).contiguous())
    err=float((x0._restore(x0._spectrum)-(x0.y-x0.y.mean())).abs().max())
    assert err<3e-5,err
    _,total=_dct_power(x,16)
    patches=x.unfold(0,16,8).unfold(1,16,8)
    check=patches.var((-1,-2),correction=0)*256
    dct_error=float((check-total[:check.shape[0],:check.shape[1]]).abs().max())
    assert dct_error<2e-4,dct_error
    _,details=_haar(x,1)
    haar_error=float((details.square().sum(0)-x.unfold(0,2,1).unfold(1,2,1).var((-1,-2),correction=0)*4).abs().max())
    assert haar_error<3e-6,haar_error
    waves=[]
    for i,k in enumerate((4,12,24)):
        pattern=.5+.3*torch.cos(2*torch.pi*k*torch.arange(65,device=dev)/64)
        f=Spectral(pattern.reshape(1,1,65).expand(3,129,65).contiguous())
        energy=[float(t.square().mean()) for t in f.maps({'Q08_b1','Q08_b2','Q08_b3'}).values()]
        assert int(np.argmax(energy))==i,energy
        waves.append(energy)
    for rotation in [False,True]:
        pattern=(.5+.3*torch.cos(2*torch.pi*torch.arange(129,device=dev)/8)).expand(129,-1)
        if rotation:
            pattern=pattern.T
        direction=Spectral(pattern.expand(3,-1,-1).contiguous()).gabor(8)[:,32:-32,32:-32].mean((1,2))
        assert int(direction.argmax())==(3 if rotation else 0),direction.tolist()
    return dict(registration=reg,fft_error=err,dct_error=dct_error,haar_error=haar_error,waves=waves)


def smoke(path):
    a,b=test_windows(),test_signal()
    write(path/'smoke.json',dict(windows=a,signal=b))
    return True
