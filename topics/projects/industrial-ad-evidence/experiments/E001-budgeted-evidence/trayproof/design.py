"""OT01. The grader accepts any one defect. Complete wrong counts remain visible."""
import re
from trayproof.panel import SLOTS

PROMPT = ('\nEach compartment A through O must contain exactly one yellow pushpin. '
          'If all compartments meet this rule, output PASS. Otherwise output FAIL, '
          'then the letter of one violating compartment, then the number of yellow '
          'pushpins in that compartment. Separate fields by one space. No other text.')
ARMS = ('gold','read16','read4','image16','image4')
CAP = 12

def parse(a):
    s = a['raw'].strip()
    if a['stop'] != 'eos':
        return None
    if s=='PASS':
        return ()
    m = re.fullmatch(r'FAIL ([A-O]) ([02-9])',s)
    if m:
        return SLOTS.index(m[1]),int(m[2])

def fields(counts):
    if -1 in counts:
        return None
    return next(((i,x) for i,x in enumerate(counts) if x!=1),())

def gate(margins,cut):
    order = sorted(((v,i,2*j) for i,z in enumerate(margins) for j,v in enumerate(z)),reverse=True)
    if order[0][0]<=cut:
        return ()
    return order[0][1:] if order[0][0]>order[1][0] else None

def match(gold,p):
    if p is None:
        return False
    if not p:
        return all(x==1 for x in gold)
    i,x = p
    return x!=1 and gold[i]==x
