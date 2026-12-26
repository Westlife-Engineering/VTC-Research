"""Different locations for a Fourier operation, fixed in advance across all scales."""
from __future__ import annotations
from functools import lru_cache
import math

import numpy as np
import torch

from signalops import relational as rel
from signalops.spectral import EPS, _zero_mean, gauss, mirror_pad


def spec(controls, **settings):
    return dict(k=0,controls=controls,setup=dict(version='placement_v1',dtype='FP32',eps=EPS,**settings))


PHASE = dict(pad=32,orthonormal=True,energy_blur=2,channels=['Y','R-G','B-G'])
LUMA = dict(pad=32,orthonormal=True,energy_blur=2,channels=['Y'])
LOW_RANK = dict(block=16,rank=4,center='per spatial column',preserve_sign=True)
GRAPH = dict(block=16,rgb=6,histogram=4,anchors=512,neighbors=5,exclude_side=3,
             spectral_boundaries=[1/8,1/4,3/8],hist_energy='exclude DC, rectangular',seed=42)
COLORS = ('FChromaRaw','FChromaPhase','FColorRaw','FColorSeparate','FColorShared')
ORDERS = ('FLREnergy','FLRThenPhase','FPhaseThenLR')
GRAPHS = ('FGraphRGB','FGraphRadial','FGraphAngular','FGraphRandom')
SPECS = {
    'FLapEnergy': spec(['Q02','Q11'],input='Q02',energy_blur=2),
    'FChromaRaw': spec(['Q06'],**PHASE,operator='unwhitened chroma'),
    'FChromaPhase': spec(['FChromaRaw','Q06','Q11'],**PHASE,operator='independent whitened chroma'),
    'FColorRaw': spec(['FChromaRaw','Q11_original'],**PHASE,operator='unwhitened all'),
    'FColorSeparate': spec(['FColorRaw','FChromaPhase','Q11','Q06'],**PHASE,operator='three separate denominators'),
    'FColorShared': spec(['FColorSeparate','FColorRaw','Q11','Q06'],**PHASE,operator='joint amplitude'),
    'FLREnergy': spec(['Q18','Q11_original'],**LOW_RANK,energy_blur=2),
    'FLRThenPhase': spec(['FLREnergy','Q11','Q18','FPhaseThenLR'],**LOW_RANK,**LUMA,order='LR,P'),
    'FPhaseThenLR': spec(['FLREnergy','Q11','Q18'],**LOW_RANK,**LUMA,order='P,LR'),
    'FGraphRGB': spec(['Q19'],**dict(GRAPH,histogram=0),feature='RGB moments only'),
    'FGraphRadial': spec(['FGraphRGB','Q19','FGraphRandom'],**GRAPH,feature='RGB+radial'),
    'FGraphAngular': spec(['FGraphRGB','Q19','FGraphRadial'],**GRAPH,feature='RGB+angular'),
    'FGraphRandom': spec(['FGraphRGB','Q19'],**GRAPH,feature='RGB+shuffled radial'),
}
FUSIONS = {}
for code,source in [('Phase','Q11'),('Lap','FLapEnergy')]:
    for tag,context in [('Graph','Q19'),('Chroma','Q06')]:
        for mode in ('Sum','Product'):
            name = 'F'+code+tag+mode
            controls = [source,context]
            if code=='Phase':
                controls.append('FLap'+tag+mode)
            if mode=='Product':
                controls.append('F'+code+tag+'Sum')
            SPECS[name] = spec(controls,inputs=[source,context],normalization='per-map RMS',
                               operator='arithmetic mean' if mode=='Sum' else 'geometric mean')
            FUSIONS[name] = source,context,mode


def spectrum(x):
    return torch.fft.rfft2(mirror_pad(_zero_mean(x),32,32,32,32),norm='ortho')


def normalize(z):
    a = z.abs()
    return (z/a.clamp_min(EPS)).masked_fill(a<=EPS,0)


def energy(x):
    return gauss(x.square(),2)


def chroma(query, want, out, diag):
    r,g,b = query.rgb.unbind()
    z1,z2 = spectrum(r-g),spectrum(b-g)
    to_real = query._restore
    if want.intersection(('FChromaRaw','FColorRaw')):
        raw = to_real(z1).square()+to_real(z2).square()
        if 'FChromaRaw' in want:
            out['FChromaRaw'] = gauss(raw*0.5,2)
        if 'FColorRaw' in want:
            out['FColorRaw'] = gauss((raw+to_real(query._spectrum).square())/3,2)
    if want.intersection(('FChromaPhase','FColorSeparate')):
        colored = to_real(normalize(z1)).square()+to_real(normalize(z2)).square()
        if 'FChromaPhase' in want:
            out['FChromaPhase'] = gauss(colored*0.5,2)
        if 'FColorSeparate' in want:
            out['FColorSeparate'] = gauss((colored+to_real(normalize(query._spectrum)).square())/3,2)
    if 'FColorShared' in want:
        z0 = query._spectrum
        total = (z0.abs().square()+z1.abs().square()+z2.abs().square()).sqrt()
        divisor = total.clamp_min(EPS)
        valid = total>EPS
        values = []
        for z in (z0,z1,z2):
            scaled = (z/divisor).masked_fill(~valid,0)
            values.append(to_real(scaled).square())
        if diag is not None:
            diag['shared_energy_Y_C1_C2'] = torch.stack([v.mean() for v in values]).tolist()
        out['FColorShared'] = gauss(sum(values),2)


def low_rank_signed(x):
    h,w = x.shape
    nh,nw = (h+15)//16,(w+15)//16
    patches = rel._block_grid(rel._pad_blocks(x)).reshape(-1,256)
    if len(patches)<=5:
        return torch.zeros_like(x)
    centered = rel._center(patches,(0,))
    _,vectors = torch.linalg.eigh(centered.T @ centered)
    basis = vectors[:,-4:].contiguous()
    residual = centered - (centered @ basis) @ basis.T
    return residual.reshape(nh,nw,16,16).permute(0,2,1,3).reshape(nh*16,nw*16)[:h,:w]


def order(query,want,out,diag):
    if want.intersection(('FLREnergy','FLRThenPhase')):
        res = low_rank_signed(query.y)
        if 'FLREnergy' in want:
            out['FLREnergy'] = energy(res)
        if 'FLRThenPhase' in want:
            out['FLRThenPhase'] = energy(query._restore(normalize(spectrum(res))))
    if 'FPhaseThenLR' in want:
        phase = query._restore(normalize(query._spectrum))
        removed = low_rank_signed(phase)
        out['FPhaseThenLR'] = energy(removed)
        if diag is not None:
            diag['phase_residual_fraction'] = float(removed.square().sum()/phase.square().sum().clamp_min(EPS))


@lru_cache(maxsize=1)
def labels():
    """One bin for each full-spectrum conjugate pair. Do not permute self-conjugate bins."""
    n = 16
    radial = np.full((n,n),-1,np.int64)
    angular = radial.copy()
    orbits = []
    for i in range(n):
        for j in range(n):
            a,b = (i,j),(-i%n,-j%n)
            if a==(0,0) or a>b:
                continue
            y,x = (i+8)%n-8,(j+8)%n-8
            r2 = x*x+y*y
            radial[a] = radial[b] = sum(r2>=v for v in (4,16,36))
            direction = int(math.floor((math.atan2(y,x)%math.pi)*4/math.pi+0.5))%4
            angular[a] = angular[b] = direction
            if a!=b:
                orbits.append((a,b))
    shuffled = radial.copy()
    values = np.random.Generator(np.random.PCG64(42)).permutation([radial[a] for a,_ in orbits])
    for (a,b),v in zip(orbits,values):
        shuffled[a]=shuffled[b]=v
    return {'FGraphRadial':radial,'FGraphAngular':angular,'FGraphRandom':shuffled}


@lru_cache(maxsize=12)
def mask(name,device):
    ids = torch.tensor(labels()[name],device=device)
    return (ids[None]==torch.arange(4,device=device)[:,None,None]).float()


def graph(query,want,out,diag):
    rgb = rel._block_grid(rel._pad_blocks(query.rgb))
    moments = torch.cat((rgb.mean(dim=(-1,-2)),rgb.std(dim=(-1,-2),correction=0)),0)
    features = moments.permute(1,2,0).contiguous()
    if 'FGraphRGB' in want:
        out['FGraphRGB'] = rel._tile(rel._nonlocal_residual(features),query.y.shape)
    names = [m for m in GRAPHS[1:] if m in want]
    if not names:
        return
    blocks = rel._block_grid(rel._pad_blocks(query.y))
    z = torch.fft.fft2(_zero_mean(blocks),norm='ortho')
    power = z.real.square()+z.imag.square()
    for m in names:
        bins = torch.einsum('hwij,bij->hwb',power,mask(m,power.device))
        total = bins.sum(-1,keepdim=True)
        dist = bins / torch.where(total>0,total,1)
        dims = torch.cat((features,dist),-1)
        out[m] = rel._tile(rel._nonlocal_residual(dims),query.y.shape)
        if diag is not None:
            diag[m+'_flat'] = int((total==0).sum())
            diag[m+'_blocks'] = total.numel()


def blend(a,b,mode):
    x = a/a.square().mean().sqrt().clamp_min(EPS)
    y = b/b.square().mean().sqrt().clamp_min(EPS)
    return (x+y)*0.5 if mode=='Sum' else (x*y).sqrt()


@torch.no_grad()
def compute(names,query,*,diagnostics=True):
    want = set(names)
    assert want and want<=SPECS.keys()
    maps,diag = {},({} if diagnostics else None)
    if want.intersection(COLORS):
        chroma(query,want,maps,diag)
    if want.intersection(ORDERS):
        order(query,want,maps,diag)
    if want.intersection(GRAPHS):
        graph(query,want,maps,diag)
    mix = set(FUSIONS).intersection(want)
    deps = {part for m in mix for part in FUSIONS[m][:2]}
    if 'FLapEnergy' in want or 'FLapEnergy' in deps:
        maps['FLapEnergy'] = energy(query.maps({'Q02'})['Q02'])
    if mix:
        for m in ('Q11','Q06'):
            if m in deps:
                maps[m] = query.maps({m})[m]
        if 'Q19' in deps:
            maps['Q19'] = rel.Relational(query,None).maps({'Q19'})['Q19']
        for name in sorted(mix):
            a,b,mode = FUSIONS[name]
            maps[name] = blend(maps[a],maps[b],mode)
    return {name:maps[name].contiguous() for name in names},diag or {}
