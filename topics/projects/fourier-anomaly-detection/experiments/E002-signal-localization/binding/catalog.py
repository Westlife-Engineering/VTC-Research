"""One protocol, three distinct causal contrasts on the development data."""
from explore.catalog import BASE as ORIGINAL,NORMAL
from . import permutation,spectralring,interference

CONTROLS = ['Q01','Q02','Q03','Q04','Q06','Q11','Q19']
DIRECT = {m:ORIGINAL[m] for m in [*CONTROLS,*NORMAL]}
METHODS = {**DIRECT,**permutation.SPECS,**spectralring.SPECS,**interference.SPECS}
REPEATED = [m for m in METHODS if 'ctx' in m or m in DIRECT or m in interference.CONTROLS]
BASE = {m:METHODS[m] for m in REPEATED}
READERS = ('T','F','Rand')
K = (4,16)
assert len(METHODS)==108 and len(BASE)==28 and len(METHODS)-len(BASE)==80
TIMERS = {group:[m for m,s in METHODS.items() if s['k']==k] for k,group in [(0,'Q'),(4,'K4'),(16,'K16')]}


def packets():
    result = [CONTROLS[:5],CONTROLS[5:],*map(list,interference.PACKETS)]
    result.extend([m] for m in NORMAL)
    for k in K:
        for mode in ('Same','Ring'):
            result.append([f'K{k}ctx{mode}{v}' for v in READERS])
        # Bundle three responses per shift for one measurement of the same correspondence.
        for s in range(1,k):
            result.append([f'K{k}perm{v}{s:02d}' for v in READERS])
        for f in READERS:
            result.append([f'K{k}find{f}Read{v}' for v in READERS])
    assert sorted(m for g in result for m in g)==sorted(METHODS)
    assert all(1<=len(g)<=5 and len({METHODS[m]['k'] for m in g})==1 for g in result)
    return {g[0]:g for g in result}


PACKS = packets()
PRIMARY = {
    'Q11':['IIncoherent','IFlip','FLapEnergy'],
    'FPhaseChromaSum':['Q11','Q06','FLapChromaSum',*interference.FUSIONS],
}
for k in K:
    for reader in READERS:
        PRIMARY[f'K{k}findFRead{reader}'] = [
            f'K{k}findTRead{reader}',f'K{k}findRandRead{reader}',f'K{k}ctxRing{reader}']
    PRIMARY[f'K{k}ctxRingF'] = [f'K{k}ctx{m}' for m in ('SameF','RingT','RingRand')]


def pairs():
    # Each unnamed shift is a control draw. Its only comparisons preserve the same center readout.
    # Application-level targets are specified separately and never chosen from the draws.
    for m,cs in PRIMARY.items():
        for c in cs:
            yield m,c
    for m,s in METHODS.items():
        if m in DIRECT:
            continue
        k = s['k']
        for c in s['controls']:
            yield m,c
        if 'perm' in m:
            continue
        if not k:
            for c in ['Q01','Q03','Q04','Q19']:
                yield m,c
        else:
            if 'find' in m:
                for mode in ('Same','Ring'):
                    yield m,f"K{k}ctx{mode}{s['setup']['reader']}"
            for c in NORMAL:
                if METHODS[c]['k']==k:
                    yield m,c


PAIRS = list(dict.fromkeys(pairs()))
assert all(m!=c and METHODS[m]['k']==METHODS[c]['k'] for m,c in PAIRS)
assert all(any(m in g and c in g for g in TIMERS.values()) for m,c in PAIRS)
assert all((m,c) in PAIRS for m,cs in PRIMARY.items() for c in cs)
