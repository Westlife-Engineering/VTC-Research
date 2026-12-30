"""M9. Rotate toward or away from natural final-block readouts at a common per-cell angle."""
import hashlib

import numpy as np
import torch

from .inc_fuse import require
from .runlog import tensor_digest

NAMES = tuple(f"{k}{i}" for k in "AFJ" for i in range(4))
NATURAL = ("a",*NAMES)
ARMS = (*NATURAL,*(a+d for a in NAMES for d in "+-"))
FLOOR,CAP,LIMIT = 1/256,1/16,.005
BYTES = 13*12*3584*2


def angle(x,y):
    """Unit vectors, stable at both zero and pi."""
    return 2*np.arctan2(np.linalg.norm(x-y,axis=-1),np.linalg.norm(x+y,axis=-1))


def unit(x):
    n = np.linalg.norm(x,axis=-1,keepdims=True)
    require(np.isfinite(n).all() and (n>0).all(),"invalid row norm")
    return x/n,n


def encode(writes):
    require(set(writes)==set(NATURAL) and all(x.shape==(12,3584) and x.dtype==torch.bfloat16
            for x in writes.values()),"natural rows")
    return torch.stack([writes[a] for a in NATURAL]).contiguous().cpu().view(torch.uint8).numpy().tobytes()


def decode(raw):
    require(len(raw)==BYTES,"natural packet")
    x = torch.frombuffer(bytearray(raw),dtype=torch.bfloat16).reshape(13,12,3584)
    return dict(zip(NATURAL,x,strict=True))


def rotate(raw):
    # Identical CPU FP64 for generation and independent replay from natural bytes.
    values = decode(raw)
    x = torch.stack([values[a] for a in NATURAL]).double().numpy()
    u,n = unit(x[0])
    vs,_ = unit(x[1:])
    theta = angle(vs,u)
    orth = vs-(vs*u).sum(-1,keepdims=True)*u
    length = np.linalg.norm(orth,axis=-1,keepdims=True)
    t = np.minimum(CAP,theta.min(0))
    ok = (t>=FLOOR)&(length[:,:,0].min(0)>1.e-12)
    t[~ok] = 0.
    ortho = orth/np.where(ok[None,:,None],length,1.)
    d = n*np.cos(t[:,None])*u
    step = n*np.sin(t[:,None])*ortho
    full = np.stack((d+step,d-step),axis=1).reshape(24,12,-1)
    full[:,~ok] = x[0,~ok]
    rounded = torch.from_numpy(full).bfloat16()
    values.update(zip(ARMS[13:],rounded,strict=True))
    actual,scale = unit(rounded.double().numpy())
    alpha = angle(actual,u)
    er = np.abs(alpha-t)
    nd = np.abs(scale[:,:,0]/n[:,0]-1)
    matched = (er.max(0)<=LIMIT)&(nd.max(0)<=LIMIT)&ok
    require(torch.equal(rounded[:,~ok],values["a"][~ok].expand(24,-1,-1)),
            "inactive cell changed")
    metrics = []
    for j,a in enumerate(ARMS[13:]):
        metrics.append(dict(arm=a, angle=float(alpha[j].mean()), angle_min=float(alpha[j].min()),
          angle_max=float(alpha[j].max()), error=float(er[j].max()), norm_error=float(nd[j].max()),
          changed=int((rounded[j]!=values["a"]).any(1).sum())))
    info = dict(sha256=hashlib.sha256(raw).hexdigest(),n=len(t),active=int(ok.sum()),
                matched=int(matched.sum()),theta=t.tolist(),natural_min=float(theta.min()),
                natural_max=float(theta.max()),metrics=metrics,
                rows={a:tensor_digest(v) for a,v in values.items()})
    return values,info


def gate(n,active,matched):
    require(0<=matched<=active<=n and n>0, "invalid angular dose counts")
    return active*100>=95*n and matched*100>=99*active
