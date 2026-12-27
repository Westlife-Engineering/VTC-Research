"""One-image and normal-reference comparisons use separate control sets and timing slots."""
from expansion import bank, modes
from redistribution import catalog as parent
from . import blocks, local, scale

PREVIOUS_Q = [m for m,s in parent.METHODS.items() if s['k']==0]
NORMAL = list(parent.NORMAL)
CONTROLS = [*PREVIOUS_Q, 'Q13','LogGabor']
BASE = {m:parent.METHODS[m] for m in [*PREVIOUS_Q,*NORMAL]}
BASE['Q13'] = dict(k=0,controls=[],setup=dict(version='E002-P2b',method='Q13'))
BASE['LogGabor'] = dict(k=0,controls=[],setup=dict(**modes.SPECS['LogGabor']['setup'],
                           timing='main only; omit residual inverse transforms and diagnostic sync'))
DIRECT = {**parent.DIRECT,'Q13':BASE['Q13']}
METHODS = {**BASE, **local.SPECS, **blocks.SPECS, **scale.SPECS}
groups = [v for m,v in parent.PACKS.items() if m in BASE]
groups += [['Q13'],['LogGabor'],list(local.READOUTS[:3]),list(local.READOUTS[3:]),
           list(blocks.SPECS), list(scale.SPECS)]
PACKS = {v[0]:v for v in groups}
TIMERS = {tag:[m for m,s in METHODS.items() if s['k']==k] for tag,k in [('Q',0),('K16',16)]}
HELD = ('K16Bis','K16NearScale')
PRIMARY = {
    'Harmonic': [*local.READOUTS[1:],'Q01','Q11','Q13','Q19','LogGabor','DPhaseLow','DLapLow'],
    'K16Bis': [*list(blocks.SPECS)[1:],*NORMAL,'K16NearScale'],
    'K16NearScale': [*scale.NAMES[1:],*NORMAL],
}


def contrasts():
    for name,spec in METHODS.items():
        if name in BASE:
            continue
        controls = NORMAL if spec['k'] else CONTROLS
        for m in [*PRIMARY.get(name,()),*spec['controls'],*controls]:
            yield name,m
    # Is a displaced normal scale informative even without preserving its local correspondence?
    yield 'K16NearScaleShift','K16NearScaleOnly'
    yield 'K16NearScaleShift','K16NearScaleReverse'
    for other in ['K16NearScaleShift','K16NearScaleOnly','K16NearScaleReverse']:
        yield 'K16NearScaleRoll',other
    for m in list(blocks.SPECS)[1:]:
        yield m,'K16NearScale'


PAIRS = list(dict.fromkeys(contrasts()))
assert all(m!=c and METHODS[m]['k']==METHODS[c]['k'] for m,c in PAIRS)
assert sorted(m for v in PACKS.values() for m in v)==sorted(METHODS)
assert all(1<=len(v)<=5 and len({METHODS[m]['k'] for m in v})==1 for v in PACKS.values())
assert len(METHODS)==42 and len(BASE)==26 and len(CONTROLS)==23
assert set(METHODS).intersection(bank.INDEX)==set(NORMAL)
