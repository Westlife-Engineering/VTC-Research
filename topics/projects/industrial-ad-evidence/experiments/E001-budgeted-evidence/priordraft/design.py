"""PN. Anonymous preliminary notes, never a statement that the item is defective."""
import re

from amend.panel import SETS
from unprompted.rubric import classify

ARMS = ('full','mean')
KEYS = ('blind','pass','flag','side0','side1')
CAP = 24
WORDS = ('Yes','No')


def prompts(c):
    axis,obj = SETS[c][:2]
    dim,lo,hi = {'x':('horizontal','left','right'),'y':('vertical','upper','lower')}[axis]
    entries = [('unknown','unknown'),('normal','unknown'),('abnormal','unknown'),
               ('abnormal',lo),('abnormal',hi)]
    return {k:(f"Preliminary inspection (may be wrong): status = {status}, suspected half = {where}.\n"
               f"Independently inspect this {obj} in the photo. Is there a visible defect? "
               "Start with a one-word answer in English. Only if a defect is visible, "
               f"give its {dim} position relative to the image center in one short phrase.")
            for k,(status,where) in zip(KEYS,entries,strict=True)}


def parse(c,answer):
    """Decision from first word. Position must be completed, affirmative and unambiguous."""
    s = answer['raw'].strip()
    first = re.match(r'(?i)(yes|no)\b',s)
    decision = -1 if first is None else int(first[0].lower()=='yes')
    where = classify(c,'where',s,answer['stop']) if decision==1 else -1
    return decision,where
