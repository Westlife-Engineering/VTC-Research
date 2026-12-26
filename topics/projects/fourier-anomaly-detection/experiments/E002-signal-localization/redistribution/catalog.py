"""Local response concentration and conditional spectral crossings in distinct reference budgets."""
from explore.catalog import BASE as PREVIOUS
from . import local, crossing

Y_Q = ['Q01','Q02','Q03','Q04','Q06','Q11','Q19']
DCT = ['Q09','Q09_high','Q09_non_dc']
CONTROLS = [*Y_Q,*DCT]
NORMAL = ['K16RGB','K16Std','K16Near']
DIRECT = {m:PREVIOUS[m] for m in [*Y_Q,*NORMAL]}
DIRECT.update({m:dict(k=0,controls=[],setup=dict(source='E002/P2b',name=m)) for m in DCT})
METHODS = {**DIRECT,**local.SPECS,**crossing.SPECS}
REPEATED = [*Y_Q,*NORMAL,'FLapEnergy']
BASE = {m:METHODS[m] for m in [*REPEATED,*DCT]}
PACKS = {g[0]:list(g) for g in [Y_Q[:5],Y_Q[5:],DCT,*local.PACKETS,*[[m] for m in NORMAL]]}
PACKS.update(crossing.PACKS)
TIMERS = {group:[m for m,s in METHODS.items() if s['k']==k] for k,group in [(0,'Q'),(16,'K16')]}
PRIMARY = {
    'DPhaseLow':['Q11','DPhaseRMS','DPhaseFraction','DPhaseDC','DPhaseShuffle','DLapLow','Q19'],
    'DLapLow':['FLapEnergy','DLapRMS','DLapFraction','DLapDC','DLapShuffle','Q19'],
    'K16xCross':['K16xT','K16xD','K16xH','K16xLaplacian','K16xRaw','K16xUncentered','K16xScramble',*NORMAL],
}


def comparisons():
    for m in METHODS:
        if m in BASE:
            continue
        k = METHODS[m]['k']
        for c in [*PRIMARY.get(m,()),*METHODS[m]['controls'],*(NORMAL if k else CONTROLS)]:
            yield m,c
    for src in ('Phase','Lap'):
        tag = 'D'+src
        # Separate the effect of discarding intensity from the effect of changing the band.
        for other in ('Fraction','Shuffle','DC'):
            yield tag+other,tag+'RMS'
    for alt in ('Q09_high','Q09_non_dc'):
        yield 'Q09',alt


PAIRS = list(dict.fromkeys(comparisons()))
assert len(METHODS)==32 and len(BASE)==14 and len(REPEATED)==11
assert all(m!=c and METHODS[m]['k']==METHODS[c]['k'] for m,c in PAIRS)
assert all(any(m in names and c in names for names in TIMERS.values()) for m,c in PAIRS)
assert sorted(m for g in PACKS.values() for m in g)==sorted(METHODS)
assert all(1<=len(g)<=5 and m==g[0] and len({METHODS[x]['k'] for x in g})==1 for m,g in PACKS.items())
assert all((m,c) in PAIRS for m,cs in PRIMARY.items() for c in cs)
