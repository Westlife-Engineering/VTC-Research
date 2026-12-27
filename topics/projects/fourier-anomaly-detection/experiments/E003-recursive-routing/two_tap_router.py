"""R52. Omit the layer-16 readout, not the block from the tower. Single active trajectory."""
from __future__ import annotations
import numpy as np
import torch
import binary_gate as bg
from control import digest
from frontend import FULL_GRID,Product,native
import joint
from route_arms import row_signature

TRIPLE=["r50_no16_ub","r50_no16_j"]
BINARY=["r30_no16_pkb_ub","r30_no16_pkb_j"]
ARMS=TRIPLE+BINARY
TAPS=(8,24)
KEEP=(0,1,3)
UB=bg.old.UP_BASE
LF=bg.old.LOW_FIXED
B=bg.old.SIDE
J="j12_joint"


def needs(arm):
    if arm not in ARMS:raise KeyError(arm)
    return TAPS,("merger","layer8","layer24")+(("window3",) if arm in TRIPLE else ())


def fitted(normal):
    if normal.ndim!=3 or normal.shape[1:]!=(4,576) or normal.dtype!=np.float32:
        raise ValueError("full support LOO required during cold start")
    x=np.take(normal,KEEP,axis=1).astype(float)
    layer=bg.old.location_scale(x,(0,2))
    risk,_,_=bg._risk(bg.old.standardize(x,layer).mean(1))
    return dict(layers=layer,PKB0131=bg.old.location_scale(risk))


def classify(arm,values,fit,k):
    if k!=192 or values.shape!=(3,576) or arm not in ARMS:
        raise ValueError("two active taps and a 192-row budget required")
    z=bg.old.standardize(values[None].astype(float),fit["layers"])
    raw,_,_=bg._risk(z.mean(1))
    risk=float((bg.old.standardize(raw,fit["PKB0131"])/bg.old.MAD_TO_SD)[0])
    if not np.isfinite(risk):raise ValueError("nonfinite risk")
    signals=dict(PKB0131=risk)
    if risk<bg.old.RISK_THRESHOLD:return "L",LF,signals
    action=J if arm in (TRIPLE[1],BINARY[1]) else UB
    if arm in BINARY:return "H",action,signals
    mass=np.cumsum(np.sort(np.maximum(z[:,1:].mean(1),0),axis=1)[:,::-1],axis=1,dtype=float)[0]
    ratio=float(mass[47]/mass[191]) if mass[191]>0 else 0.
    assert 0<=ratio<=1
    signals["CP31"]=ratio
    return ("U",action,signals) if ratio>=bg.old.CONCENTRATION_THRESHOLD else ("B",B,signals)


def select(f,arm,fit,k,inspect):
    maps=torch.stack([f.a,*(f.layer(t) for t in TAPS)]).cpu().numpy()
    branch,action,signals=classify(arm,maps,fit,k)
    low=branch=="L"
    local=branch=="B"
    if not low:f._sim_parts=None
    residual=f.residual if low else None
    gram=f.gram
    a=f.local if local else maps[0]
    if action==J:
        order,_=joint.select(a,gram,k,"joint")
        info=dict(action=J,x=None,steps=k,tracks={J:k})
    else:
        order,info=native.select(action,FULL_GRID,k,gram,a,residual,trace=False)
    assert info["action"]==action and info["tracks"]=={action:k}
    info.update(branch=branch,signals=signals,dual=False,local_used=local,residual_used=low,
                bank_bytes=f.transferred,active_taps=list(TAPS))
    if inspect:
        info.update(maps_sha=row_signature(maps),gram_sha=row_signature(gram),
                    merger_sha=row_signature(maps[0]),anomaly_sha=row_signature(a))
    return order,info


class Host:
    def __init__(self,product,arm):
        self.arm=arm
        _,fields=needs(arm)
        self.raw={key:product.raw[key] for key in fields}
        assert "layer16" not in self.raw
        self.fields=bg._online_fields()
        sizes={k:t.nbytes for k,t in self.raw.items()}
        if arm in (TRIPLE[1],BINARY[1]):joint.native()
        new=not hasattr(product,"_r52_params")
        if new:product._r52_params=fitted(product.normal)
        self.fit=product._r52_params
        stats=sum(v.nbytes for pair in self.fit.values() for v in pair)
        assert stats==64
        self.new_statistic_bytes=stats if new else 0
        self.resident_bytes=sum(sizes.values())+stats
        fit_sha=digest({k:[x.tolist() for x in pair] for k,pair in self.fit.items()})
        self.metadata=dict(references=product.n,tensors=sizes,tensor_bytes=sum(sizes.values()),
                           statistic_bytes=stats,resident_bytes=self.resident_bytes,
                           pinned=all(x.is_pinned() for x in self.raw.values()),source=product.source_sha,
                           normal=product.normal_sha,fit_sha=fit_sha,merger_bytes=sizes["merger"],
                           middle_bytes=sizes["layer8"]+sizes["layer24"],window_resident_bytes=sizes.get("window3",0))

    def pick(self,p,k=192,*,inspect=False):
        if p.shape!=FULL_GRID or k!=192 or not set(TAPS)<=p.blocks.keys():
            raise ValueError("missing tap or incorrect grid")
        if inspect:assert set(p.blocks)==set(TAPS)
        f=self.fields(p,self)
        order,r=select(f,self.arm,self.fit,k,inspect)
        required={"merger","layer8","layer24"}
        if r["local_used"]:required.add("window3")
        assert f.loaded==required and f._sim_parts is None and "layer16" not in f.saved
        assert r["local_used"]==(f._local is not None)
        assert r["residual_used"]==("nn" in f.saved)==(f._residual is not None)
        for key in ("references","merger_bytes","middle_bytes","window_resident_bytes",
                    "statistic_bytes","resident_bytes","fit_sha"):
            r[key]=self.metadata[key]
        r["window_bytes"]=r["window_resident_bytes"] if r["local_used"] else 0
        assert r["bank_bytes"]==r["merger_bytes"]+r["middle_bytes"]+r["window_bytes"]
        return order,r


def bind(shared,arm):
    h=Host(shared,arm)
    assert h.metadata["pinned"]
    return h


def preload(name,arm,*,pin=True):
    h=Host(Product(name,needs(arm)[1],pin=pin),arm)
    assert not pin or h.metadata["pinned"]
    return h


def pick(f,arm,k=192):
    assert "layer16" not in f.bank.raw
    if not hasattr(f.bank,"_r52_hosts"):f.bank._r52_hosts={}
    slots=f.bank._r52_hosts
    if arm not in slots:slots[arm]=Host(f.bank,arm)
    return slots[arm].pick(f.p,k,inspect=True)


def audit(root,frozen):
    from two_tap_verify import audit as check
    return check(root,frozen)
