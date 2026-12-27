"""Guarded normalization of a Q11 map and its matched controls. See CHALLENGER.md."""
from __future__ import annotations

import torch

from harmonics.local import _ring
from signalops.spectral import EPS, Spectral, box_mean, gauss

PARENT='Q11'
NAMES=('RingPhase','RingShift','BoxPhase','RingLap','LapEnergy','RingChroma')


def _background(x):
    return _ring(x.unsqueeze(0))[0] / (33**2-15**2)


def _normalize(x,b):
    # Full-image mean stabilizes quiet surroundings. Reverse order is not equivalent in FP32.
    return x / (x.mean()+b+EPS)


@torch.no_grad()
def compute(names,q:Spectral) -> dict[str,torch.Tensor]:
    names=tuple(names)
    want=set(names)
    if not names or len(names)!=len(want) or not want.issubset(NAMES):
        raise ValueError('expected distinct supported readouts')
    if (q.rgb.dtype!=torch.float32 or q.rgb.ndim!=3 or q.rgb.shape[0]!=3 or not q.rgb.numel()
            or torch.get_num_threads()!=1 or torch.is_autocast_enabled(q.rgb.device.type)):
        raise ValueError('expected nonempty FP32 RGB CHW with one CPU thread and no autocast')
    if not torch.isfinite(q.rgb).all():
        raise ValueError('nonfinite RGB')
    out={}
    if want.intersection(NAMES[:3]):
        phase=q.maps({'Q11'})['Q11']
        if want.intersection(NAMES[:2]):
            b=_background(phase)
            if 'RingPhase' in want:
                out['RingPhase']=_normalize(phase,b)
            if 'RingShift' in want:
                h,w=phase.shape
                out['RingShift']=_normalize(phase,torch.roll(b,(h//2,w//2),(0,1)))
        if 'BoxPhase' in want:
            out['BoxPhase']=_normalize(phase,box_mean(phase,33))
    if want.intersection(('RingLap','LapEnergy')):
        amplitude=gauss(q.maps({'Q02'})['Q02'].square(),2)
        if 'RingLap' in want:
            out['RingLap']=_normalize(amplitude,_background(amplitude))
        if 'LapEnergy' in want:
            out['LapEnergy']=amplitude
    if 'RingChroma' in want:
        chroma=q.maps({'Q06'})['Q06']
        out['RingChroma']=_normalize(chroma,_background(chroma))
    return {k:out[k].contiguous() for k in names}
