"""Geometry is in the 392x392 pixel-center coordinate system. Angles have period 180."""
import json
import re
import numpy as np

from traceqa.panel import SIDE, WORDS, angle, delta

BUDGET = 2048
Y,X = np.indices((SIDE,SIDE))
CLOCK = np.array([[0,1],[-1,0]])


def rotate(x):
    return np.asarray(x) @ CLOCK + [SIDE-1,0]


def parse(answer):
    if answer["stop"] != "eos":
        return None,None
    s = answer["raw"].strip()
    block = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```",s,re.S)
    try:
        parts = json.loads(block[1] if block else s)
    except ValueError:
        return None,None
    if not isinstance(parts,list) or not parts:
        return None,None
    word = parts[0].lower() if isinstance(parts[0],str) else ""
    word = word if word in WORDS else None
    ends = parts[1:]
    if len(ends)!=2 or not all(isinstance(p,list) and len(p)==2 and
            all(type(i) is int and 0<=i<SIDE for i in p) for p in ends) or ends[0]==ends[1]:
        return word,None
    return word,np.array(ends,dtype=float)


def review(seg):
    # Squared distance to the *finite* segment. Canonical endpoint order, raster-order ties.
    (x,y),(u,v) = sorted(map(tuple,seg))
    a,b = u-x,v-y
    dx,dy = X-x,Y-y
    if a or b:
        t = np.clip((a*dx+b*dy)/(a*a+b*b),0,1)
        dx,dy = dx-t*a,dy-t*b
    cost = np.round(dx*dx+dy*dy,9).ravel()
    limit = np.partition(cost,BUDGET-1)[BUDGET-1]
    take = cost<limit
    take[np.flatnonzero(cost==limit)[:BUDGET-int(take.sum())]] = True
    assert take.sum()==BUDGET
    return take.reshape(SIDE,SIDE)


def projected(x):
    # Preserve each source mask pixel as one vote, even for downsampling.
    j,i = np.floor(x+.5).astype(int).T
    assert min(i.min(),j.min())>=0 and max(i.max(),j.max())<SIDE
    return i,j


def vec(seg):
    return seg[1]-seg[0]


def segment(c,v):
    return c + np.outer([-.5,.5],v)


def tip_error(a,b):
    return min(np.linalg.norm(a-bb,axis=1).max() for bb in (b,b[::-1]))


def assess(truth, pixels, label, answer):
    word,seg = parse(answer)
    v = vec(truth)
    c = truth.mean(axis=0)
    length = np.linalg.norm(v)
    def coverage(line):
        return float(review(line)[pixels].mean()) if line is not None else 0.
    out = dict(word=word,valid=seg is not None,said=word==label,
               oracle=coverage(truth),oracle_turn=coverage(segment(c,v@CLOCK)),
               oracle_disk=coverage(segment(c,[0,0])))
    spoken = None
    if word:
        theta = np.deg2rad(45*WORDS.index(word))
        spoken = length*np.array([np.cos(theta),np.sin(theta)])
    out["true_word"] = coverage(segment(c,spoken) if word else None)
    out.update(center_error=None,tip_error=None,angle_error=None,ratio=None,consistent=False,
               center=False,tips=False,axis=False,path=0.,turn=0.,disk=0.,true_axis=0.,true_mid=0.,
               true_angle=0.,word_path=0.,predicted=None)
    if seg is not None:
        h = seg.mean(axis=0)
        w = vec(seg)
        size = np.linalg.norm(w)
        middle = np.linalg.norm(c-h)
        ends = tip_error(seg,truth)
        err = delta(angle(w),angle(v))
        out.update(center_error=float(middle),tip_error=float(ends),angle_error=err,ratio=float(size/length),
                   center=bool(middle<=28),tips=bool(ends<=28),axis=err<=22.5,
                   consistent=bool(word and delta(angle(w),45*WORDS.index(word))<=22.5),
                   path=coverage(seg),turn=coverage(segment(h,w@CLOCK)),disk=coverage(segment(h,[0,0])),
                   true_axis=coverage(segment(c,w*length/size)),true_mid=coverage(segment(c,w)),
                   true_angle=coverage(segment(h,v*size/length)),
                   word_path=coverage(segment(h,spoken*size/length) if word else None),predicted=seg.tolist())
    out["half"] = out["path"]>=.5
    out["joint"] = out["said"] and out["half"]
    return out
