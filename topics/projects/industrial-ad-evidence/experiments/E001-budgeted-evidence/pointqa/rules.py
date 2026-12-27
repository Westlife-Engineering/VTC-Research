"""NL01. Score one point per query. Boxes are half-open in the unresized RGB."""
from itertools import permutations
import json
from math import hypot,sqrt
import re

import numpy as np


def parse(raw,stop,loose=False):
    if stop!="eos":
        return None
    if loose:
        # Diagnostic only: accept a wrapper but no extra number or nested list.
        m=re.fullmatch(r"[^0-9\[\]()]*([\[(])\s*([0-9]+)\s*,\s*([0-9]+)\s*([\])])[^0-9\[\]()]*",raw)
        if not m or (m[1]+m[4]) not in ("[]","()"):
            return None
        a=[int(m[2]),int(m[3])]
    else:
        try:
            a=json.loads(raw)
        except (ValueError,TypeError):
            return None
    if type(a)!=list or len(a)!=2 or any(type(x)!=int or not 0<=x<392 for x in a):
        return None
    return tuple(a)


def scale(xy):
    return None if xy is None else tuple((x+.5)/392 for x in xy)


def grade(xy,boxes):
    if xy is None:
        return 0,sqrt(2.)
    x,y=xy
    assert 0<=x<=1 and 0<=y<=1 and len(boxes)
    hit=any(a<=x<c and b<=y<d for a,b,c,d in boxes)
    gap=min(hypot(max(a-x,x-c,0.),max(b-y,y-d,0.)) for a,b,c,d in boxes)
    return int(hit),gap


def null(matrix,groups,fixed=True):
    # matrix[i,j] compares prediction i to truth j. Include all within-source permutations.
    out=np.zeros(1)
    for g in sorted(set(groups)):
        idx=np.flatnonzero(np.asarray(groups)==g)
        stats=[sum(matrix[i,j] for i,j in zip(idx,perm)) for perm in permutations(idx)
               if fixed or all(idx[j]!=v for j,v in enumerate(perm))]
        assert len(stats)>0
        out=(out[:,None]+np.array(stats)[None,:]).ravel()
    return out


def diagnostic(raw,stop):
    """Post-hoc shape diagnosis. Never infer a box from two pairs."""
    if stop!="eos":
        return "truncated",None
    clean=raw.strip()
    fenced=re.fullmatch(r"\x60\x60\x60(?:json)?\s*([\s\S]*?)\s*\x60\x60\x60",clean)
    if fenced:
        clean=fenced[1]
    try:
        value=json.loads(clean)
    except ValueError:
        return "non_json",None
    def pair(v):
        return type(v)==list and len(v)==2 and all(type(k)==int and 0<=k<392 for k in v)
    if pair(value):
        return "single",tuple(value)
    if type(value)==list and value and all(pair(z) for z in value):
        first=tuple(value[0])
        if len(value)==1:
            return "nested_one",first
        if len(value)>2:
            return "more_than_two",first
        if value[0]==value[1]:
            return "two_equal",first
        return "two_distinct",first
    return "unresolved",None
