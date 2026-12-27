"""NL01b. Parse strict bbox_2d, then score centers and single-box overlap."""
import json
from math import sqrt
import re

from pointqa.rules import grade

SIDE=392


def unique(pairs):
    if len(pairs)!=len(dict(pairs)):
        raise ValueError("non-unique JSON key")
    return dict(pairs)


def parse_box(raw,stop,side=SIDE):
    assert isinstance(side,int) and side>0
    if stop!="eos":
        return "cap",None
    wrapped=re.fullmatch(r"\s*\x60\x60\x60(?:json)?\s*([\s\S]*?)\s*\x60\x60\x60\s*",raw)
    try:
        data=json.loads(wrapped[1] if wrapped else raw,object_pairs_hook=unique)
    except ValueError:
        return "non_json",None
    if not (type(data)==list and len(data)==1 and type(data[0])==dict and set(data[0])=={"label","bbox_2d"}
            and data[0]["label"]=="defect"):
        return "schema",None
    coords=data[0]["bbox_2d"]
    if type(coords)!=list or len(coords)!=4 or not all(type(x)==int for x in coords):
        return "syntax",None
    a,b,c,d=coords
    if not all(0<=x<=side for x in coords):
        return "range",None
    if a>c or b>d:
        return "reverse",None
    if a==c or b==d:
        return "empty",None
    return "ok",tuple(x/side for x in coords)


def fixed(xy):
    x,y=xy
    w=14/SIDE
    return max(0,x-w),max(0,y-w),min(1,x+w),min(1,y+w)


def center(box):
    if box is None:
        return None
    a,b,c,d=box
    return (a+c)/2,(b+d)/2


def area(box):
    if box is None:
        return 0.
    a,b,c,d=box
    return (c-a)*(d-b)


def evaluate(box,truth):
    if box is None:
        return 0,sqrt(2.),0.,0,0
    x,y,u,v=box
    overlap=[]
    for t in truth:
        a,b,c,d=t
        inter=max(0,min(u,c)-max(x,a))*max(0,min(v,d)-max(y,b))
        overlap.append(inter/(area(box)+area(t)-inter))
    score=max(overlap)
    return (*grade(center(box),truth),score,int(score>0),int(score>=.5))
