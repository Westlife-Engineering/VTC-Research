"""W1. Transfer a four-way image preference without transmitting the readout alarm."""
from __future__ import annotations

import numpy as np
import torch

from .locks import ROOT
from .spatial_readout import QUADS, HEADS, load_head, readout

PATH = ROOT/"scores/spatial-readout-20261228T002148Z-gpu41-b6a5dfda-1300-40cb-aa44-f437236a1c9e/heads.npz"
SHA = "7d48de5e037b5c58461236d22ff1edb00e92bde9eb0172afbfd8abd35c233c0a"
# Same input width, same location and fixed visual budget. A zero mask isolates the new projection.
SPECS = dict(w1_null=(None,"global"),w1_peak=("peak","global"),w1_mass=("mass","global"),
             w1_mass_local=("mass","local"),w1_shape=("shape","global"),
             w1_shape_q=("shape_q","global"),w1_shape_z=("shape_z","global"),
             w1_shape_q_local=("shape_q","local"))
FEATURES = tuple(SPECS)


def config(feature):
    name,layout = SPECS[feature]
    return dict(layout=layout,rule=name,labels="route" if name in HEADS else None,
                head_sha256=SHA if name in HEADS else None,quad_ids=list(QUADS))


def normalized(values):
    v=np.asarray(values,dtype=np.float64)
    if v.shape!=(4,) or not np.isfinite(v).all():
        raise ValueError("expected four finite estimates")
    x = v-v.mean()
    # Do not provide a common offset or a scalar magnitude as a surrogate for visibility.
    norm = np.linalg.norm(x)
    return np.zeros(4,np.float32) if norm<1e-9 else (2*x/norm).astype(np.float32)


def distribute(idx, vector, layout):
    if layout not in ("global","local") or vector.shape!=(4,) or idx.ndim!=1:
        raise ValueError("invalid W1 distribution")
    if layout=="global":
        return vector.expand(len(idx),-1)
    quadrant = 2*(idx//16>=8).long()+(idx%16>=8).long()
    return torch.nn.functional.one_hot(quadrant,4)*vector


@torch.no_grad()
def content(pair,slot,feature,control=None):
    if feature not in SPECS or slot["meta"]["name"]!="wide" or pair.hw!=(16,16) or len(pair.refs)!=1:
        raise ValueError("W1 requires one 448 support and fixed wide inspection positions")
    name,layout=SPECS[feature]
    idx=slot["idx"]
    if len(idx) not in (16,64):
        raise ValueError("unsupported W1 budget")
    if name is None:
        preference=np.zeros(4,np.float32)
    else:
        head=load_head(PATH,SHA,len(idx),name) if name in HEADS else None
        preference=normalized(readout(pair,slot,name,head)[0])
    if control not in (None,"off","x","y","xy"):
        raise ValueError("invalid W1 coordinate intervention")
    # Swapping axes acts on a normalized vector before any local broadcast.
    flips={None:0,"off":0,"x":1,"y":2,"xy":3}
    perm=[i^flips[control] for i in range(4)]
    preference=torch.as_tensor(preference[perm],device=idx.device,dtype=torch.float32)
    signal=distribute(idx,preference,layout)
    gate=torch.full((len(idx),1),float(control!="off" and name is not None),device=idx.device)
    slot["meta"].update(quadrant_signal=config(feature),flip=control,preference=preference.tolist())
    return torch.cat((gate,signal),1)
