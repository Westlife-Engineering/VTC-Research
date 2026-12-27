"""OF01. Two independent binary attributes and one report with four candidate corrections."""
from amend.panel import SETS

LETTERS = "ABCD"
HALVES = {"x":("left half","right half"),"y":("upper half","lower half")}
OPERATIONS = ("neither field","the location only","the defect type only","both fields")


def description(c,code):
    axis,obj,types,names = SETS[c]
    return names[code//2]+", "+HALVES[axis][code%2]


def option(items,reverse):
    options = tuple(reversed(items)) if reverse else items
    return " ".join(f"{k}. {a}." for k,a in zip(LETTERS,options))+" Reply with the option letter only."


def questions(c):
    axis,obj,types,names = SETS[c]
    positions = HALVES[axis]
    intro = f"This {obj} has exactly one annotated defect. Use the image frame for location. "
    both = [description(c,s) for s in range(4)]
    out = {}
    for b in (0,1):
        out["kind"+str(b)] = intro+"What defect type is present? "+option(names,b)
        out["where"+str(b)] = intro+"Where is the defect? "+option(positions,b)
        out["joint"+str(b)] = intro+"Which inspection report correctly describes this defect? "+option(both,b)
    for b in (0,1):
        for i in range(4):
            out[f"edit{b}.{i}"] = (intro+f"The draft inspection report says: {both[i]}. "
              "Check the type and the location separately. Which fields must be changed to correct this report? "+
              option(OPERATIONS,b))
    return out


def external(c,code):
    return "Verified inspection result: "+description(c,code)+". "


def spec(k):
    if k.startswith("edit"):
        return "edit",int(k[4]),int(k[-1]),4
    return k[:-1],int(k[-1]),None,4 if k.startswith("joint") else 2


def desired(k,code):
    task,order,draft,n = spec(k)
    return dict(kind=code//2,where=code%2,joint=code,edit=code^(draft or 0))[task]


def index(k,value):
    _,order,_,n = spec(k)
    assert 0<=value<n
    return n-1-value if order else value


def parse(k,a):
    s = a["raw"].strip()
    n = spec(k)[3]
    if a["stop"]=="eos" and len(s)==1 and s in LETTERS[:n]:
        return index(k,LETTERS.index(s))
    return -1
