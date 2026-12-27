"""NQ01. Frozen vocabulary, prompts and answer grammar for a one-part repair."""
import re
from common import parent_file,read_jsonl,sha
from locofields.data import SAFE
from repairqa.audit import PARTS
from scorecard import read

STANDARD=(1,1,2,2)
ARMS=("full","mean","raster","small")
LETTERS="ABCD"
ACTIONS=("Add","Remove")
LEVELS=("Low","High")
WORDS=tuple(LETTERS+"0123456789")+ACTIONS+LEVELS
NAMES=("long screws","short screws","hexagonal nuts","round split washers")
COUNTS=PARTS+("total",)
KEYS=("part","level","repair","copy","job","backwards")+COUNTS


def qa():
    context=("A standard bag has 1 long screw (A), 1 short screw (B), 2 hexagonal nuts (C) "
             "and 2 round split washers (D). Only one of these four counts differs by exactly one in the photo. ")
    repair="Starting with the photographed bag, make it match the standard bag. "
    copy="Starting with a standard bag, make it match the photographed bag. "
    action="Should you add or remove one piece? Reply only Add or Remove."
    joint="Choose Add or Remove and one part code A, B, C or D. "
    lines=[
        context+"Which part count is wrong? Reply with just its code A, B, C or D.",
        context+"Is the total number of pieces in the photo too high or too low? Reply only High or Low.",
        context+repair+action,
        context+copy+action,
        context+repair+joint+"Write only the action then the code separated by a space.",
        context+repair+joint+"Write only the code then the action separated by a space."]
    lines.extend("How many "+s+" are in this bag? Answer with one digit only, using 0 if none." for s in NAMES)
    lines.append("How many individual metal pieces are in this bag in total? Count all screws, nuts and washers. "
                 "Answer with one digit only.")
    assert len(set(lines))==len(KEYS)
    return dict(zip(KEYS,lines,strict=True))


def parse(k,text):
    value=text.strip().removesuffix(".").strip()
    if k in COUNTS:
        return value if re.fullmatch("[0-9]",value) else ""
    parts=value.split()
    vocab={"part":[LETTERS],"repair":[ACTIONS],"copy":[ACTIONS],"level":[LEVELS],
           "job":[ACTIONS,LETTERS],"backwards":[LETTERS,ACTIONS]}[k]
    if len(parts)!=len(vocab):
        return ""
    words=[v.capitalize() for v in parts]
    if not all(w in tuple(allowed) for w,allowed in zip(words,vocab)):
        return ""
    return " ".join(words)


def inventory(part,delta):
    assert part in PARTS and delta in (-1,1)
    return tuple(n+delta*(part==k) for n,k in zip(STANDARD,PARTS))


def targets(part,delta):
    qty=inventory(part,delta)
    letter=LETTERS[PARTS.index(part)]
    sign=1 if delta>0 else 0
    act=ACTIONS[sign]
    return dict(part=letter,level=LEVELS[sign],repair=act,copy=ACTIONS[1-sign],
                job=act+" "+letter,backwards=letter+" "+act,
                **dict(zip(COUNTS,map(str,(*qty,sum(qty))),strict=True)))


def resolve(counts):
    if len(counts)!=4 or not all(re.fullmatch("[0-9]",u) for u in counts):
        return ""
    delta=[int(v)-n for v,n in zip(counts,STANDARD)]
    if sum(map(abs,delta))!=1:
        return ""
    i=next(j for j,d in enumerate(delta) if d)
    return targets(PARTS[i],delta[i])["job"]


def images(panel):
    h=read(panel)
    assert h["prompts"]==qa() and h["n"]==48 and h["words"]==list(WORDS)
    path=parent_file(h["inputs"][1],"inputs.jsonl")
    assert sha(path.read_bytes())==h["digest"]
    data=read_jsonl(path)
    assert len(data)==len({r["sha256"] for r in data})==h["n"]
    assert all(set(r)==set(SAFE) and r["category"]=="screw_bag" for r in data)
    return data
