"""R57. Continue each LF trajectory with independently frozen base and residual distances."""
from __future__ import annotations
import numpy as np
import frozen_lf
import residual_track as track
import live_cuts as live
from route_arms import row_signature

PARENT,LOW=track.PARENT,track.LOW
OFF="r46_no_cover"
CHECK=["r57_identity","r57_no_cover"]
ARMS=[f"r57_{name}_{cover}" for name in ("rank","base","both") for cover in ("on","off")]
ALL=[*CHECK,*ARMS]
SPECS={a:dict(freeze_base=i//2 in (2,3),freeze_rank=i//2 in (1,3),cover=i%2==0) for i,a in enumerate(ALL)}


def needs(arm):
    if arm not in SPECS:raise KeyError(arm)
    return live.needs(PARENT)


def pick(f,arm,k=192):
    needs(arm)
    if k!=192:raise ValueError("R57 uses 192 rows")
    if not hasattr(f,"_r57"):
        f._r57=track._common(f,k)
    st=f._r57
    assert st["bank"] is f.bank and st["maps"] is f.maps and st["gram"] is f.gram
    if "high" in st:
        return st["high"].copy(),dict(st["meta"],action=live.JOINT,x=None,steps=k,
                tracks={live.JOINT:k},residual_used=False,residual_sha=None,intervention=None)
    if "residual" not in st:
        st["residual"]=f.residual
        st["residual_sha"]=row_signature(st["residual"])
    opts=SPECS[arm]
    order=frozen_lf.select(f.gram,f.maps[0],st["residual"],k=k,**opts)
    if arm in CHECK:
        expected,_=track.select(track.CHECK if arm==CHECK[0] else OFF,f.gram,f.maps[0],st["residual"])
        assert np.array_equal(order,expected)
    return order,dict(st["meta"],action=LOW,x=None,steps=k,tracks={LOW:k},residual_used=True,
                      residual_sha=st["residual_sha"],intervention=opts)


def audit(root,f):
    from frozen_verify import audit as verify
    return verify(root,f)
