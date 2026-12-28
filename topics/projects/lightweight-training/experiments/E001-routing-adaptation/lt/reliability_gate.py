"""W2. Apply a single scalar to the local W1 residual; keep its map and location fixed."""
import hashlib
import numpy as np
import torch

from . import quadrant_signal as quad
from .spatial_reliability import continuous, config as gate_config
from .spatial_readout import load_head, readout
from .score_io import check

FEATURE = "w1_shape_q_local"
MODES = ("unit", "gap", "angle", "permuted_gap")
SEED = 20261228


def config(mode):
    check(mode in MODES, "unknown W2 mode")
    return dict(version="w2-1", mode=mode, estimator=gate_config("angle" if mode=="angle" else "gap"),
                shuffle="train_batch_rotation" if mode=="permuted_gap" else None, seed=SEED)


def validate(c, name, k):
    check(c["w2"]==config(c["w2"]["mode"]) and c["readout"]==quad.config(FEATURE) and
          c["feature"]==FEATURE and c["ref_k"]==[16] and c["slots"]==[0] and
          c["side"]==448 and k==c["k"] and k in (16,64) and c["routes"]==[name]==["wide"]
          and c["require_cache"] and c["action"] in ("train","eval"), "invalid W2 scope")
    check(not any(c.get(s) for s in ("menu","auxiliary","contrast","control","quadrant_flip",
                                    "type_control","map_factor","key_access","content_control",
                                    "scan_order","context_control","route_k","train_mass","pool")),
          "unexpected W2 intervention")
    if c["action"]=="train":
        check(c["objects_per_step"]==8 and c["panels"]==["tune"] and
              c["fields"]==["vis","type","loc"] and c.get("epochs",1)==1, "W2 training scope")


@torch.no_grad()
def apply(routes, slot, c):
    """Log raw inputs for a posteriori replay. Forward only W1 preference and one gain."""
    from .evidence import add_evidence
    idx=slot["idx"]
    validate(c,slot["meta"]["name"],len(idx))
    add_evidence(routes,slot,"map")
    head=load_head(quad.PATH,quad.SHA,len(idx),"shape_q")
    scores,_=readout(routes,slot,"shape_q",head)
    estimates=continuous(scores)
    preference=torch.as_tensor(quad.normalized(scores),device=idx.device)
    vector=quad.distribute(idx,preference,"local")
    mode=c["w2"]["mode"]
    gain=1. if mode=="unit" else float(estimates[c["w2"]["estimator"]["rule"]])
    gate=torch.full((len(idx),1),gain,dtype=torch.float32,device=idx.device)
    slot["extra"]=torch.cat((slot["extra"],gate,vector),dim=-1)
    assert slot["extra"].shape==(len(idx),13)
    slot["meta"].update(quadrant_signal=c["readout"],evidence=FEATURE,flip=None,
                        preference=preference.tolist(),
                        w2=dict(scores=np.asarray(scores).tolist(),cue=int(np.argmax(scores)),
                                gap=float(estimates["gap"]),angle=float(estimates["angle"]),
                                own=gain, applied=gain, donor=None))


def donors(step, n):
    """Random cyclic shift within this training batch. The draw is independent of any labels."""
    check(n==8 and step>=0,"W2 requires a full train batch")
    data=f"w2/{SEED}/{step}".encode()
    offset=1+int.from_bytes(hashlib.sha256(data).digest()[:8],"big")%(n-1)
    return [(i+offset)%n for i in range(n)]


def assign(slots, positions, step, mode):
    check(mode in MODES and len(slots)==len(positions)==len(set(positions))==8,"W2 group")
    perm=donors(step,len(slots)) if mode=="permuted_gap" else list(range(len(slots)))
    gains=[v["meta"]["w2"]["own"] for v in slots]
    for v,j in zip(slots,perm):
        check(np.isfinite(gains[j]) and 0<=gains[j]<=1,"invalid W2 coefficient")
        v["meta"]["w2"].update(applied=gains[j], donor=positions[j])
        v["extra"][:,8].fill_(gains[j])


def prepare(host, rows, batch, c, model, step):
    """Freeze only the image-side slots ahead of each update; no LLM state is shared."""
    from .learn import inputs
    validate(c,"wide",c["k"])
    built={}
    for item in batch:
        i=item["i"]
        routes=host.images(rows[i],c["slots"],must_hit=True)
        slots=inputs(routes,item["route"],item["k"],c,model)
        built[i]=(routes,slots)
    assign([s[-1] for _,s in built.values()],list(built),step,c["w2"]["mode"])
    return built
