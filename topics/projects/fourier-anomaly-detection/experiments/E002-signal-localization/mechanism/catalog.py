"""Mechanism study only, with paired controls and no access to confirmation outcomes."""
from explore.catalog import BASE as PREVIOUS,NORMAL
from . import angular,dependence

CONTROLS = ['Q01','Q02','Q03','Q04','Q06','Q11','Q11_original','Q12','Q19']
BASE = {m:PREVIOUS[m] for m in [*CONTROLS,*NORMAL]}
METHODS = {**BASE,**angular.SPECS,**dependence.SPECS}
SIMPLE = ['Q01','Q03','Q04']
assert len(METHODS)==39
TIMERS = {group:[m for m,s in METHODS.items() if s['k']==k] for k,group in [(0,'Q'),(4,'K4'),(16,'K16')]}
PRIMARY = {'APlus':['Q11','AMinus'],'ATaperPlus':['Q11','ATaperMinus']}
PACKS = {'Q01':CONTROLS[:5],'Q11':CONTROLS[5:],'APlus':list(angular.SPECS),**{m:[m] for m in NORMAL}}
for k in (4,16):
    for pos in ('Same','Align'):
        packet = [f'K{k}dep{pos}{m}' for m in ('Full','Equi','Diag','Total','RGB')]
        PACKS[packet[0]] = packet
        PRIMARY[packet[0]] = [*packet[1:],*[m for m in NORMAL if METHODS[m]['k']==k]]


def contrasts():
    for m,s in METHODS.items():
        if m in BASE:
            continue
        controls = [*s['controls'],*PRIMARY.get(m,[])]
        if s['k']:
            controls.extend(v for v in NORMAL if METHODS[v]['k']==s['k'])
        else:
            controls.extend([*SIMPLE,'Q02','Q11','Q12','Q19'])
        for r in dict.fromkeys(controls):
            assert r!=m and s['k']==METHODS[r]['k']
            yield m,r


PAIRS = list(contrasts())
assert len(PAIRS)==len(set(PAIRS))
assert all((m,c) in PAIRS for m,cs in PRIMARY.items() for c in cs)
assert all(any(m in group and c in group for group in TIMERS.values()) for m,c in PAIRS)
assert sorted(m for names in PACKS.values() for m in names)==sorted(METHODS)
assert all(op==names[0] and len(names)<=5 and len({METHODS[m]['k'] for m in names})==1 for op,names in PACKS.items())
assert set(angular.SPECS)=={'APlus','AMinus','ATaperPlus','ATaperMinus'}
