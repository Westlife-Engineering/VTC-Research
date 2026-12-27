"""MU02 deterministic geometry in original image coordinates. No inference inputs."""
from fractions import Fraction as F
import re

HALF=F(1,2)
THIRD=F(1,3)
BUFFER=F(1,20)
SHIFT=F(1,10)


def describe(value):
    words=set(re.findall("[a-z]+",value.lower()))
    assert words<={"top","left","right","center","bottom","corner","side","on","the","of","box","candle",
                   "bottle","label","cap","in","all","over","middle","can","lead","pcb","body","at","surface"},value
    if words&{"all","label","cap","body"}:
        return "unmapped",(None,None)
    kind="layout" if words&{"candle","lead"} else "part" if words&{"box","bottle","can","pcb"} else "frame"
    y=-1 if "top" in words else 1 if "bottom" in words else 0 if words&{"center","middle"} else None
    x=-1 if "left" in words else 1 if "right" in words else 0 if "center" in words else None
    if x is None and y is None:
        return "unmapped",(None,None)
    return kind,(x,y)


def coords(b):
    if not b or not b.get("gt_boxes"):
        return "missing",[]
    w,h=b["width"],b["height"]
    if w<=0 or h<=0 or any(not (0<=x<u<=w and 0<=y<v<=h) for x,y,u,v in b["gt_boxes"]):
        return "invalid",[]
    return "ok",[((F(x,w),F(u,w)),(F(y,h),F(v,h))) for x,y,u,v in b["gt_boxes"]]


def mid(segment):
    return (segment[0]+segment[1])/2


def check_axis(c,v):
    if v==0:
        return 0 if THIRD<=c<=2*THIRD else -1 if c<THIRD else 1
    z=(c-HALF)*v
    return 0 if z>=BUFFER else -1 if z<=-BUFFER else None


def fits_edge(segment,v):
    lo,hi=segment
    return (hi<=HALF if v==-1 else lo>=HALF if v==1 else THIRD<=lo<=hi<=2*THIRD)


def grid(c):
    return -1 if c<THIRD else 1 if c>THIRD*2 else 0


def evaluate(rects,anchor):
    vec=[(k,v) for k,v in enumerate(anchor) if v is not None]
    if not rects or not vec:
        return dict(state="unavailable",edge=False,thirds=False,disputed="",each=[])
    per=[[check_axis(mid(r[k]),v) for k,v in vec] for r in rects]
    good=all(all(code==0 for code in q) for q in per)
    disputed="".join("xy"[k] for j,(k,_) in enumerate(vec)
                     if len({q[j] for q in per})==1 and per[0][j] in (-1,1))
    return dict(state="support" if good else "opposed" if disputed else "unclear",
                edge=good and all(fits_edge(r[k],v) for r in rects for k,v in vec),
                thirds=all(grid(mid(r[k]))==v for r in rects for k,v in vec),
                disputed=disputed,each=per)


def displacement(a,b,va,vb):
    # Score all sign-consistent axes separately. No weighting by box area.
    shifts={}
    for k,(x,y) in enumerate(zip(va,vb,strict=True)):
        if x is None or y is None or x==y or not a or not b:
            continue
        values=[(mid(rb[k])-mid(ra[k]))*(1 if y>x else -1) for ra in a for rb in b]
        shifts["xy"[k]]=(min(values),max(values))
    opposed="".join(k for k,(_,hi) in shifts.items() if hi<=-SHIFT)
    outcome=("unavailable" if not shifts else "forward" if all(lo>=SHIFT for lo,hi in shifts.values())
             else "reverse" if len(opposed)==len(shifts) else "unclear")
    return dict(outcome=outcome,axes="".join(shifts),opposite=opposed,
           zero=bool(shifts) and all(lo>0 for lo,hi in shifts.values()),
           **{axis+which:float(v) for axis,span in shifts.items() for which,v in zip(("low","high"),span,strict=True)})
