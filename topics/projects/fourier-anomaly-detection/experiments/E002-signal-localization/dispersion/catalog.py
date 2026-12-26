"""Fixed-location readout and fixed-readout location contrasts on the same images."""
from .operators import SPECS

LOCATION = ['PhiD','Q11','PhiNegTop','PhiMeanTop','PhiNegD','RawD','LapD']
SWAPS = ['PhiDLocRaw','PhiDLocQ19']
assert set(SPECS)==set(LOCATION+SWAPS)
CONTROLS = ['Q11']
BASE = {'Q11':SPECS['Q11']}
METHODS = SPECS
PACKS = dict(PhiD=[*LOCATION,*SWAPS])
TIMERS = dict(direction=LOCATION[:5],position=['PhiD',*LOCATION[5:],*SWAPS])
PRIMARY = dict(PhiD=LOCATION[1:])
PAIRS = [('PhiD',m) for m in LOCATION[1:]]
PAIRS += [(m,'PhiD') for m in SWAPS]
PAIRS += [('PhiNegTop','Q11'),('PhiMeanTop','Q11'),('PhiNegD','Q11')]
PAIRS.append(('PhiMeanTop','PhiNegTop'))
assert all(v['k']==0 for v in SPECS.values())
assert len(set(PAIRS))==len(PAIRS)
assert all((m,c) in PAIRS for m,s in SPECS.items() for c in s['controls'])
assert all(any(m in group and c in group for group in TIMERS.values()) for m,c in PAIRS)
