"""DINO26b1. Known subpatch coordinates on separate synthetic workpieces.

Sample a uniform random phase at one location inside each of twenty
macrotiles. Render several shapes with the same signed RGB increments.
The edited pieces are the historical development fit normals only. Never
use this set to refit detection or choose a threshold.
"""
import numpy as np
from PIL import Image
from common import sha

SEED=26115
SHAPE=("round","line","arc")
SIZES=(48,128,320,640,1024)
STRENGTH=(48,96,144)
R=60


def generate(im,base,site):
    assert im.size==(1024,1024) and im.mode=="RGB"
    rng=np.random.default_rng([SEED,int(base),site])
    gy,gx=divmod(site,5)
    cy=int(128+192*gy+rng.integers(192))
    cx=int(132+152*gx+rng.integers(152))
    amount=SIZES[(base+site)%5]
    strength=STRENGTH[(base+site//5)%3]
    angle=rng.uniform(0,2*np.pi)
    y,x=np.mgrid[-R:R+1,-R:R+1].reshape(2,-1)
    u=x*np.cos(angle)+y*np.sin(angle)
    v=y*np.cos(angle)-x*np.sin(angle)
    # Changing aspect and curvature do not alter the histogram of deltas.
    r=max(12.,np.sqrt(amount)*1.6)
    w=amount/(np.pi*r)
    fields=(x**2+y**2,(u/r)**2+(v/w)**2,(u/r)**2+((v-.45*u*u/r+.1125*r)/w)**2)
    orders=[np.argsort(g,kind="stable")[:amount] for g in fields]
    window=np.s_[cy-R:cy+R+1,cx-R:cx+R+1]
    src=np.asarray(im)
    tile=src[window].reshape(-1,3).astype(np.int16)
    triple=np.stack([tile[j] for j in orders])
    cap=np.rint(strength*(1-.5*np.arange(amount)/amount))[:,None].astype(int)
    up=np.minimum(255-triple.max(0),cap)
    down=np.minimum(triple.min(0),cap)
    delta=up if np.sum(up**2)>=np.sum(down**2) else -down
    # Preserve rare inactive examples and visibly flag for training.
    live=np.any(delta!=0,axis=1)
    for k,order in enumerate(orders):
        mod=tile.copy()
        mod[order]+=delta
        assert mod.min()>=0 and mod.max()<=255
        out=src.copy()
        out[window]=mod.reshape(2*R+1,2*R+1,3)
        # Save the exact support in the source frame. Use its centroid
        # as the target rather than nominal integer geometry.
        iy,ix=cy+y[order[live]],cx+x[order[live]]
        assert ((iy>=0)&(ix>=0)&(iy<1024)&(ix<1024)).all()
        labels=dict(site=site,base=base,shape=SHAPE[k],cy=cy,cx=cx,angle=angle,area=amount,
            strength=strength,changed=int(live.sum()),dy=float(iy.mean()+.5) if live.any() else cy+.5,
            dx=float(ix.mean()+.5) if live.any() else cx+.5,polarity=int(np.sign(delta.sum())),
            energy=int(np.sum(delta**2)),signature=sha(delta.tobytes()),digest=sha(out.tobytes()))
        yield Image.fromarray(out),labels,(iy*1024+ix).astype(np.int32)
