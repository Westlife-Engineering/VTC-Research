"""Development-only exploration matrix. A packet shares arithmetic in quality only."""
from __future__ import annotations

from expansion import bank
from . import bands,context,placement

CONTROLS = [
    'Q01','Q02','Q03','Q04','Q06','Q11','Q11_original','Q12','Q15','Q15_mean',
    'Q15_b1','Q15_b2','Q15_b3','Q18','Q19','Q20','Q22',
]
NORMAL = [f'K{k}{kind}' for k in (4,16) for kind in ('RGB','Std','Near')]
BASE = {m:dict(k=0,controls=[],setup=dict(source='E002/P2b',name=m)) for m in CONTROLS}
BASE.update({m:dict(k=bank.INDEX[m][0],controls=[],setup=bank.SPECS[m]['setup']) for m in NORMAL})
METHODS = {**BASE,**bands.SPECS,**placement.SPECS,**context.SPECS}
assert len(METHODS)==len(BASE)+len(bands.SPECS)+len(placement.SPECS)+len(context.SPECS)
SIMPLE = ['Q01','Q03','Q04']
TIMERS = {group:[m for m,s in METHODS.items() if s['k']==k] for k,group in [(0,'Q'),(4,'K4'),(16,'K16')]}


def packets():
    groups = [
        ['Q01','Q02','Q03','Q04','Q06'],['Q11','Q11_original','Q12'],
        ['Q15','Q15_mean','Q15_b1','Q15_b2','Q15_b3'],['Q18','Q19','Q20','Q22'],
        ['FRawMasked','FBandBalance','FBandFlat'],['FKurtosis','FPowerTotal','FPowerTotalPhase',
                                                   'FPowerBands','FPowerBandsPhase'],
        [*placement.COLORS],[*placement.ORDERS,'FLapEnergy'],[*placement.GRAPHS],
    ]
    for tag in ('Graph','Chroma'):
        groups.append([m for m in placement.FUSIONS if tag in m])
    for m in NORMAL:
        groups.append([m])
    for k in (4,16):
        names = [m for m,s in context.SPECS.items() if s['k']==k]
        groups.extend([names[:5],names[5:9],names[9:]])
    flat = [m for v in groups for m in v]
    assert sorted(flat)==sorted(METHODS)
    assert all(len(g)<=5 and len({METHODS[m]['k'] for m in g})==1 for g in groups)
    return {v[0]:v for v in groups}


PACKS = packets()
# These contrasts drive the interpretation. Other listed comparisons are contextual.
PRIMARY = {
    'FBandBalance': ['FRawMasked','Q11'],
    'FBandFlat': ['FRawMasked','Q11'],
    'FKurtosis': ['Q15','Q15_mean'],
    'FPowerBandsPhase': ['FPowerBands','FPowerTotalPhase'],
    'FLRThenPhase': ['FLREnergy','Q11','FPhaseThenLR'],
    'FPhaseThenLR': ['FLREnergy','Q11'],
    'FChromaPhase': ['FChromaRaw','Q06'],
    'FColorShared': ['FColorSeparate','FColorRaw','Q11'],
    'FGraphRadial': ['FGraphRandom','Q19','FGraphRGB'],
    'FGraphAngular': ['Q19','FGraphRGB'],
}
for name,(a,b,mode) in placement.FUSIONS.items():
    if a=='Q11':
        PRIMARY[name] = [a,b,name.replace('Phase','Lap')]
for k in (4,16):
    prefix=f'K{k}ctx'
    PRIMARY[prefix+'RingF'] = [prefix+c for c in ('SameF','RingRand','RingT','RingRGB')]
    PRIMARY[prefix+'RingJoint'] = [prefix+c for c in ('RingF','RingC','RingTC','RingInd','RingShift','RingRandC')]


def comparisons():
    pairs=[]
    for m,s in METHODS.items():
        if m in BASE:
            continue
        opponents = list(s['controls'])
        if s['k']:
            opponents.extend([v for v in NORMAL if METHODS[v]['k']==s['k']])
        else:
            opponents.extend([*SIMPLE,'Q19'])
        for rival in dict.fromkeys(opponents):
            assert s['k']==METHODS[rival]['k'] and rival!=m
            pairs.append((m,rival))
    assert all((m,r) in pairs for m,controls in PRIMARY.items() for r in controls)
    return pairs


PAIRS = comparisons()
