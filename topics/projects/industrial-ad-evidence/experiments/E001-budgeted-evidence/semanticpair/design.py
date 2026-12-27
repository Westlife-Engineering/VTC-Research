"""Fixed conditions. Selection never observes whether a defect is in the window."""
from hashlib import sha256
from semanticpair.cards import COLOUR,QUALITY
WORDS = COLOUR+QUALITY
CODES = ("LR.p.p","LR.m.p")
SHADES = {"rgb":None,"base":0,"plus":6,"minus":-6}


def blind_order(ids):
    assert len(set(ids))==2
    return 1 if min(ids,key=lambda x:sha256(("C11e/"+x).encode()).digest())==ids[0] else -1
