"""Z9. Extend the Z5 registry for a single isolated worker after protocol validation."""
from . import vision_position as vp
from .score_io import check

VERSION = "global-subset-v1"
PLANS = {f"{op}{i}_{axis}": (axis, (i,) if op=="only" else tuple(j for j in vp.GLOBAL if i!=j))
         for op in ("only","omit") for i in vp.GLOBAL for axis in ("h","v")}


def install(plan):
    """Worker-local. Existing Z5 names cannot be overwritten."""
    check(plan in PLANS and vp.GLOBAL==(7,15,23,31),"Z9 unknown block set")
    check(vp.PLANS.setdefault(plan,PLANS[plan])==PLANS[plan],"Z9 cache name conflict")


def activate(c):
    plan = c["vision_position"]
    check(c["vision_subset"]==VERSION and c["action"] in ("prepare","eval") and c["k"]==64 and
          c["panels"]==["dev1","dev2"] and c["stop"] is None, "Z9 fixed development protocol")
    check(not any(c.get(k) for k in ("coordinate_edit","tile_factor","key_access","selector",
              "coordinate_cue","key_depth","key_share","context_template","context_transfer","core_context",
              "split_signal","binding_signal","readout","swap","order")), "Z9 standalone")
    if c["action"]=="eval":
        a = "e1_map" if c.get("feature") else "m512"
        check(c["routes"]==["vp_fixed","vp_active"] and c["adapter"]=="z9_"+plan+"_"+a and
              c["arch"]=="m512" and c["label"]=="Z9-"+plan+"-"+a and c["init"],"Z9 eval roles")
    else:
        check(c["routes"]==["wide"] and c["label"]=="Z9-cache-"+plan,"Z9 cache identity")
    install(plan)
    vp.validate(c)
