"""Paired post-resize changes. Coordinates measured from pixel edges, not centers."""
import numpy as np
from PIL import Image

from common import sha


def center(axis,phase,side):
    assert axis in ("x","y") and side in (0,1) and phase in (0,1)
    if axis=="x":
        return (70+252*side,168+14*phase)
    return (112+14*phase,168+56*side)


def pair_set(im,axis):
    orig = np.asarray(im)
    assert orig.shape==(392,392,3) and orig.dtype==np.uint8
    y,x = np.mgrid[-24:24,-24:24]+.5
    r2 = x*x+y*y
    profiles = {"spot":np.exp(-.5*(r2/36)**4),"light":np.exp(-.5*r2/100)}
    tiles = {}
    for phase in range(2):
        for side in range(2):
            cx,cy = center(axis,phase,side)
            sl = np.s_[cy-24:cy+24,cx-24:cx+24]
            tiles[phase,side] = sl,orig[sl].astype(float)

    def render(tile,kind,a):
        v = (tile+a*profiles[kind][...,None]).clip(0,255).round()
        return v,float(np.linalg.norm(v-tile))

    def limit(s):
        return min(render(v,"spot",s*180)[1] for sl,v in tiles.values())

    sign = max((1,-1),key=limit)
    target = limit(sign)
    assert target>0
    for (phase,side),(sl,tile) in tiles.items():
        for kind in profiles:
            lo,hi = 0.,180.
            for _ in range(16):
                mid = .5*(lo+hi)
                value,norm = render(tile,kind,sign*mid)
                if norm<target:
                    lo = mid
                else:
                    hi = mid
            assert abs(norm/target-1)<.004
            arr = orig.copy()
            arr[sl] = value
            ys,xs = np.where((arr!=orig).any(-1))
            assert np.all(((xs if axis=="x" else ys)>=196)==side)
            cx,cy = center(axis,phase,side)
            assert xs.min()<cx<=xs.max() and ys.min()<cy<=ys.max()
            assert norm==np.linalg.norm(arr.astype(float)-orig)
            yield Image.fromarray(arr),dict(axis=axis,phase=phase,side=side,kind=kind,
                center=[cx,cy],bbox=[int(a) for a in (xs.min(),ys.min(),xs.max()+1,ys.max()+1)],
                changed=len(xs),amplitude=sign*mid,l2=norm,target=target,digest=sha(arr.tobytes()))
