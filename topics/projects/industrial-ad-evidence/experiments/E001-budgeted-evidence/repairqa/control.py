"""NQ02. Factorial intervention with a measured total or no measured total."""
import re
from itertools import product
from repairqa.design import ACTIONS,qa

FORMS=("word","letter")
DIRECTIONS=("repair","copy")
NOTES=("absent","5","7")
ORDER=(0,1)
TOKENS=("Add","Remove","A","B")
SETTINGS=tuple(product(NOTES,FORMS,DIRECTIONS,ORDER))
BRIDGE=("repair","copy")


def prompt(note,form,direction,order):
    assert (note,form,direction,order) in SETTINGS
    ctx="A standard bag contains exactly 6 metal pieces. The bag in the photo has one more or one fewer. "
    if note!="absent":
        ctx+=f"An external count reports {note} metal pieces in the photographed bag. "
    ask=("Starting with the photographed bag, make it match the standard bag. " if direction=="repair" else
         "Starting with a standard bag, make it match the photographed bag. ")
    a,b=ACTIONS[::1-2*order]
    if form=="word":
        return ctx+ask+f"{a} one piece or {b} one piece? Reply only {a} or {b}."
    return ctx+ask+f"A. {a} one piece. B. {b} one piece. Reply only A or B."


def questions():
    q=qa()
    out=[q[k] for k in BRIDGE]+[prompt(*s) for s in SETTINGS]
    assert len(set(out))==26
    return out


def parse_control(raw,form,order):
    word=raw.strip().removesuffix(".").strip().capitalize()
    if form=="letter":
        return ("AB".index(word)^order) if re.fullmatch("[AB]",word) else -1
    assert form=="word"
    return ACTIONS.index(word) if word in ACTIONS else -1


def semantic_gap(scores,form,order,direction):
    # Positive points to the state with seven pieces, regardless of output mapping.
    add,remove,a,b=scores
    margin=remove-add if form=="word" else (b-a)*(1-2*order)
    return margin if direction=="repair" else -margin


def action(delta,direction):
    assert delta in (-1,1) and direction in DIRECTIONS
    return int(delta>0)^int(direction=="copy")
