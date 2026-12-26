"""Fixed single-image comparisons motivated by the §2.6 BEMD observations."""
from . import operators

CONTROLS = ['Q01','Q02','Q03','Q04','Q11','Q13','Q14','Q15','Q19']
BASE = {m:dict(k=0,controls=[],setup=dict(source='E002/P2b',name=m)) for m in CONTROLS}
METHODS = {**BASE,**operators.SPECS}
FIRST = ['BFull','BFullAbs','BFirst','BPhase','BFft']
SECOND = ['BOne','BOneAbs','TentE','TentAbs','BLong']
THIRD = ['BWhiteEach','BWhiteSum','BFullSmooth','BHighSmooth','TentWhite']
PACKS = {group[0]:group for group in [CONTROLS[:5],CONTROLS[5:],FIRST,SECOND,THIRD]}
TIMERS = dict(sifting=[*CONTROLS,*FIRST,*SECOND],whitening=['Q01','Q02','Q04','Q11','Q19','BFull',*THIRD])
PRIMARY = {
    'BFull':['Q13','Q14','Q15'],
    'BWhiteEach':['BWhiteSum','BFullSmooth','TentWhite','Q11'],
}
QUESTIONS = {
    'replicate':('BFull',PRIMARY['BFull']),
    'iterative':('BFull',['BOne','BFirst','TentE']),
    'no_cancellation':('BFull',['BFullAbs']),
    'mode_phase':('BFft',['BPhase']),
    'native_mode_phase':('BFull',['BPhase']),
    'whiten_modes':('BWhiteEach',PRIMARY['BWhiteEach']),
    'whiten_sum':('BWhiteSum',['BHighSmooth','Q11']),
}
EXPLICIT = {
    'BFull':[*PRIMARY['BFull'],'BFullAbs','BOne','BFirst','TentE','BPhase','BFft','Q01','Q02','Q03','Q04','Q11','Q19'],
    'BFullAbs':['BOneAbs','TentAbs','Q04'],
    'BFirst':['BOne','TentE'],
    'BFft':['BPhase'],
    'BOne':['BOneAbs','TentE','Q02','Q04','Q19'],
    'BOneAbs':['TentAbs'],
    'TentE':['TentAbs','Q02','Q04','Q19'],
    'BLong':['BFull','BFirst','BOne','Q19'],
    'BWhiteEach':[*PRIMARY['BWhiteEach'],'BFull','Q01','Q02','Q04','Q19'],
    'BWhiteSum':['BHighSmooth','BFull','Q11','Q19'],
    'TentWhite':['Q11','Q19'],
    'BFullSmooth':['BHighSmooth','BFull','Q11','Q19'],
    'BHighSmooth':['Q04','Q11'],
}
PAIRS = [(m,r) for m,cs in EXPLICIT.items() for r in cs]
assert set(FIRST+SECOND+THIRD)==set(operators.SPECS)
assert sorted(m for p in PACKS.values() for m in p)==sorted(METHODS) and len(METHODS)==24
assert len(PAIRS)==len(set(PAIRS)) and all(m!=r for m,r in PAIRS)
assert all(METHODS[m]['k']==0 for m in METHODS)
assert all((m,c) in PAIRS for m,cs in QUESTIONS.values() for c in cs)
assert all((m,c) in PAIRS for m,spec in METHODS.items() for c in spec['controls'])
assert all(any(m in group and c in group for group in TIMERS.values()) for m,c in PAIRS)
