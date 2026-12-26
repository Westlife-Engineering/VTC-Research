"""Numerics before opening development images. Contains no split information."""
import hashlib
import math
import torch
from signalops.provenance import canonical, write, digest
from signalops.spectral import Spectral
from signalops.windows import gpu_select, AREAS
from .catalog import OPS, permission
from .worker import compute, fit, tick, verify_maps
from .bank import nearest


def test_search():
    g = torch.Generator(device='cuda').manual_seed(42)
    a = torch.randn(9,31,10,device='cuda',generator=g)
    b = torch.randn(10,3073,device='cuda',generator=g)
    for i in (0,10,511,512,3072):
        b[:,i] = a[0,0]
    b[:,752] = b[:,1042] = a[0,2]
    b[:,-2] = a[-1,-1]
    values,indices = nearest(a,b)
    exact = torch.cdist(a.view(-1,10),b.T,compute_mode='donot_use_mm_for_euclid_dist')
    want,arg = exact.min(1)
    torch.testing.assert_close(values.view(-1),want,rtol=1e-6,atol=1e-6)
    assert torch.equal(indices.view(-1).long(),arg) and int(indices[0,0])==0
    assert int(indices[0,2])==752 and int(indices[-1,-1])==3071
    return dict(n=len(arg),m=b.shape[1],error=float((values.flatten()-want).abs().max()))


def texture(w,h,i,constant):
    if constant:
        return Spectral(torch.full((3,h,w),0.5,device='cuda'))
    g = torch.Generator(device='cuda').manual_seed(42+i)
    y = torch.arange(h,device='cuda',dtype=torch.float32)[:,None]
    x = torch.arange(w,device='cuda',dtype=torch.float32)[None,:]
    z = (0.44 + 0.125*torch.sin(2*math.pi*x/16) + 0.18*torch.cos(2*math.pi*(x-y)/8)
         + 0.11*torch.sin(2*math.pi*(3*x+y)/73))
    rgb = (z+0.06*torch.rand((3,h,w),generator=g,device='cuda')).clamp_(0,1)
    if i==0:
        rgb[:,:4,:5] = 1
        rgb[0,h//2,w//2] = 0
    return Spectral(rgb)


def trial(name,w,h,constant,repeat):
    torch.cuda.reset_peak_memory_stats()
    k = permission(name)
    uids = [digest(['synthetic',i]) for i in range(k)]
    refs = [texture(w,h,i+1,constant) for i in range(k)]
    model,meta,loo = fit(name,refs,uids,k>1 and w==2448)
    if k>1 and w==2448:
        assert len(loo)==k and all(v['uid'] not in v['train'] for v in loo)
        meta['heldout_count'] = len(loo)
    del refs
    summaries = []
    for _ in range(repeat):
        q = texture(w,h,0,constant)
        begin = tick()
        maps,info,nearest_idx = compute(name,q,model)
        ms = (tick()-begin)*1e-6
        verify_maps(maps,OPS[name]['outputs'],[w,h])
        canonical(info)
        record,_ = gpu_select(maps[name],digest(['pilot',w,h]),w,h,AREAS)
        hashes = {m:hashlib.sha256(v.contiguous().cpu().numpy()).hexdigest() for m,v in maps.items()}
        if nearest_idx is not None:
            assert int(nearest_idx.max())<k*nearest_idx.numel()
        summaries.append(dict(ms=ms,windows=record,hashes=hashes,diagnostics=info))
        del maps,q
    if repeat>1:
        assert summaries[0]['hashes']==summaries[1]['hashes'], (name, 'non-repeatable maps')
        assert summaries[0]['windows']==summaries[1]['windows']
    return dict(size=[w,h],constant=constant,reference=meta,runs=summaries,peak=torch.cuda.max_memory_allocated())


@torch.no_grad()
def check(path,req):
    m = req['op']
    result = dict(op=m,protocol=req['protocol'],trials=[])
    if m.endswith('Near'):
        result['exact'] = test_search()
    for w,h,c,n in req['synthetic']:
        result['trials'].append(trial(m,w,h,c,n))
    write(path/'pilot.json',result)
