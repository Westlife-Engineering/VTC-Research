"""N3. Distinguish a uniform, image-level residual from centered direction cues."""
from functools import lru_cache
import math

import torch

from .locks import ROOT
from . import visibility_readout as vis, quadrant_signal as quad
from .score_io import check


FEATURE = "w1_shape_q_local"
PATH = ROOT/"scores/visibility-readout-20261228T023830Z-gpu41-9dd8872c-a83e-448e-87df-8bbd453484c5/heads.json"
SHA = "8d488b9754ce7e50dfcee1313431b09109b36450f66cf3ed0e74bc05d9e3054e"
MODES = ("constant_off","constant_center","peak_off","peak_center","peak_local","shape_center",
         "level_center","map_center")
VERSION = "image-direction-v1"


def config(mode):
    check(mode in MODES, "unknown N3 policy")
    image,direction=mode.split("_")
    return dict(mode=mode,version=VERSION,image=image,direction=direction,
                head_sha256=SHA if image in ("peak","shape") else None)


def validate(c):
    check(c["split_signal"]==config(c["split_signal"]["mode"])
          and c["readout"]==quad.config(FEATURE) and c["feature"]==FEATURE
          and c["side"]==448 and c["taps"]==c["ref_k"]==[16] and c["slots"]==[0]
          and c["k"] in (16,64) and c["arch"]=="m512" and c["init"]
          and c["deterministic"] and c["require_cache"] and c["routes"]==["wide"]
          and c["action"] in ("train","eval"), "N3 configuration")
    check(not any(c.get(k) for k in ("auxiliary","contrast","menu","spatial","key_access",
        "project","mass_base","pool","type_control","quadrant_flip","vision_position","w2",
        "rank_transport","coordinate_edit","swap","key_share","control","map_factor","route_k",
        "reference_factor","tile_factor","pixel_mirror","context_control","train_mass")), "mixed N3")
    if c["action"]=="train":
        check(c["fields"]==["vis","type","loc"] and c["panels"]==["tune"]
              and c["objects_per_step"]==8 and c["lr"]==.001 and c.get("epochs",1)==1
              and not c.get("n3_control"),"N3 fit")
    else:
        check(c.get("n3_control") in (None,"off","x","y","xy","neutral","reflect"), "N3 control")
        if c.get("n3_control") in ("neutral","reflect"):
            check(c["split_signal"]["image"] in ("peak","shape"), "requires scalar readout")


def center(_, args, signal):
    """A single image per call. All selected tokens contribute equally to the mean."""
    check(signal.ndim==2 and signal.shape[0] in (16,64) and signal.dtype==torch.float32,
          "expected one query image before packing")
    return signal - signal.mean(0,keepdim=True)


def configure(model,c):
    validate(c)
    check(model.feature==FEATURE and not hasattr(model,"n3_bound"), "wrong N3 model")
    spec=c["split_signal"]
    model.name += "-n3-"+spec["mode"]
    model.n3_bound = spec["mode"]
    if spec["direction"]=="center":
        model.content_up.register_forward_hook(center)


@lru_cache(maxsize=2)
def head(image):
    return vis.load_head(PATH,SHA,image)


def exposure(original, image, direction, probability=None):
    check(original.ndim==2 and original.shape[1]==13 and original.dtype==torch.float32,
          "N3 expected W1 input")
    check(direction in ("local","off","center"), "N3 direction")
    out=original.clone()
    if image=="level":
        out[:,:8]=original[:,:8].mean(0,keepdim=True)
    elif image=="constant":
        out[:,:8]=0.
    elif image in ("peak","shape"):
        check(probability is not None and math.isfinite(probability) and 0<=probability<=1,
              "N3 score")
        out[:,:8]=2*probability-1
    else:
        check(image=="map","N3 image")
    if direction=="off":
        out[:,8:]=0.
    # All direction gates must be uniform, including any fixed yet masked control.
    check(bool(torch.all(out[:,8]==out[0,8])), "unequal direction gains")
    return out


@torch.no_grad()
def apply(routes,slot,c,model):
    from .evidence import add_evidence
    validate(c)
    spec = c["split_signal"]
    check(model is not None and getattr(model,"n3_bound",None)==spec["mode"]
          and slot["meta"]["name"]=="wide" and len(slot["idx"])==c["k"], "wrong N3 readout")
    intervention=c.get("n3_control")
    flip=intervention if intervention in ("off","x","y","xy") else None
    add_evidence(routes,slot,FEATURE,quadrant_flip=flip)
    image=spec["image"]
    score=probability=used=None
    if image in ("peak","shape"):
        score,probability=vis.readout(routes,head(image))
        used=.5 if intervention=="neutral" else 1-probability if intervention=="reflect" else probability
    slot["extra"]=exposure(slot["extra"],image,spec["direction"],used)
    slot["meta"].update(split_signal=dict(**spec,score=score,probability=probability,
                                          applied=used,intervention=intervention))
