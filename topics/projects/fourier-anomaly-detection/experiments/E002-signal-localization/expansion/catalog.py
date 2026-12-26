"""Locked identities, exposure permissions, contrasts and formal timing families."""
from . import modes, background, structures, bank

CONTROLS = ('Q01','Q03','Q04','Q13','Q14','Q15','Q16','Q18','Q19','Q20','Q23','R01','R02')
SIMPLE = ('Q01','Q03','Q04')
DIAGNOSTIC_PAIRS = [('Notch','Notch_base'), ('TV_texture','Q04')]
MODULES = (modes, background, structures)
EXTRA = {m:mod for mod in MODULES for m in mod.SPECS}
OPS = {m:dict(outputs=[m], controls=[], setup=dict(version='E002-P2b')) for m in CONTROLS}
OPS.update({m:mod.SPECS[m] for m,mod in EXTRA.items()})
OPS.update(bank.SPECS)
OUTPUTS = {v:m for m,s in OPS.items() for v in s['outputs']}
assert len(OUTPUTS) == sum(len(s['outputs']) for s in OPS.values())
assert all(s['outputs'][0]==m and set(s['controls']) <= OPS.keys() for m,s in OPS.items())


def permission(m):
    if m in bank.INDEX:
        return bank.INDEX[m][0]
    return int(m in ('R01','R02','BlockPC'))


def contrasts():
    for m,s in OPS.items():
        if not s['controls']:
            continue
        comparisons = list(s['controls'])
        if permission(m)==0:
            comparisons.extend(SIMPLE)
        elif permission(m)==1:
            comparisons.extend(('R01','R02'))
        for other in dict.fromkeys(comparisons):
            assert permission(m) == permission(other)
            yield m,other


# The same device measures each entire family and resolution, all classes.
# Repeated simple controls are timed in each family but never pooled twice.
TIMERS = {
    'modes': [*SIMPLE,'Q13','Q14','Q15','LogGabor','VMD','BEMD'],
    'ring': [*SIMPLE,'Q16','OSCFAR','TV'],
    'godec': [*SIMPLE,'Q18','GoDec'],
    'rpca': [*SIMPLE,'Q18','RPCA'],
    'mca': [*SIMPLE,'Q18','MCA'],
    'period': [*SIMPLE,'Q20','Notch','Lattice'],
    'graph': [*SIMPLE,'Q19','Graph'],
    'nfa': [*SIMPLE,'Q23','LineNFA','RegionNFA'],
    'reference': ['R01','R02','BlockPC'],
    'bank4': [m for m,(k,_) in bank.INDEX.items() if k==4],
    'bank16': [m for m,(k,_) in bank.INDEX.items() if k==16],
}
assert set(m for values in TIMERS.values() for m in values)==set(OPS)
assert all(any(m in t and o in t for t in TIMERS.values()) for m,o in contrasts())
