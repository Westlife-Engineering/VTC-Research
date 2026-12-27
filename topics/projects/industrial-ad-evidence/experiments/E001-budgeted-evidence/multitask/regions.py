"""MF02a. Matched spatial controls, for annotation-guided diagnostics only."""
from itertools import pairwise

import numpy as np
from scipy.optimize import linear_sum_assignment


def union(boxes):
    """Exact area of the union of half-open integer rectangles."""
    area = 0
    xs = sorted(set(a for x,y,X,Y in boxes for a in (x,X)))
    for left,right in pairwise(xs):
        end = None
        for y,Y in sorted((y,Y) for x,y,X,Y in boxes if x<=left and right<=X):
            area += (right-left)*max(0,Y-max(y,end if end is not None else y))
            end = max(end,Y) if end is not None else Y
    return area


def areas(b,n=7):
    w,h = b["width"],b["height"]
    boxes = []
    for x,y,X,Y in b["gt_boxes"]:
        assert all(isinstance(t,int) for t in (x,y,X,Y)) and 0<=x<X<=w and 0<=y<Y<=h
        boxes.append((x*n,y*n,X*n,Y*n))
    out = []
    for i in range(n*n):
        left,top = (i%n)*w,(i//n)*h
        pieces = [(max(x,left),max(y,top),min(X,left+w),min(Y,top+h)) for x,y,X,Y in boxes
                  if x<left+w and y<top+h and X>left and Y>top]
        out.append(union(pieces))
    assert sum(out)==union(boxes)>0 and max(out)<=w*h
    return out


def square(a,b):
    return (a//7-b//7)**2 + (a%7-b%7)**2


def plan(b):
    area = areas(b)
    pos = [i for i,x in enumerate(area) if x]
    # Fixed four-block intervention. Fill a small annotation from the closest adjacent blocks.
    target = sorted(range(49),key=lambda i:(-area[i],min(square(i,j) for j in pos),i))[:4]
    empty = [i for i,x in enumerate(area) if not x and i not in target]
    out = dict(occupied=len(pos),area=sum(area)/(49*b["width"]*b["height"]),
               fraction=sum(area[i] for i in target)/sum(area),target=target,spare=len(empty))
    if len(empty)<len(target):
        return dict(**out,control=[],eligible=False)
    # Minimise total radius mismatch before total discrepancy from the central reflection.
    # 4*72 < 1000, hence no tie-break can alter the first criterion.
    def radial(i,j):
        return abs(square(i,24)-square(j,24))
    cost = np.array([[1000*radial(i,j)+square(48-i,j) for j in empty] for i in target],dtype=int)
    row,col = linear_sum_assignment(cost)
    assert row.tolist()==list(range(4))
    control = [empty[j] for j in col]
    assert not set(target)&set(control) and len(set(control))==4 and not any(area[j] for j in control)
    return dict(**out,control=control,eligible=True,
                radial=sum(radial(i,j) for i,j in zip(target,control)),
                mirror=sum(square(48-i,j) for i,j in zip(target,control)))


def cells(indices):
    return sorted(14*(2*(i//7)+y)+2*(i%7)+x for i in indices for y in (0,1) for x in (0,1))
