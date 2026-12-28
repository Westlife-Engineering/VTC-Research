"""K5. Fixed O5 menus, two order shards, one visibility question per view."""
from pathlib import Path

from .score_io import check
from .swap_score import LOCK, PANELS

VERSION = "share-order-v1"
ARMS = ("DD","CC","CD","DC","OD","CL","C4")
SMOKE = (*ARMS,"DD_replay","CC_replay")
INIT = {
    "k5_wide":"ab21f9814845e98d3da57fc3b77cf0af5e1b207d428dcfc2290d48397436c2e2",
    "k5_full":"025722e29d516e42c52b96b985ff2be241ed20285341249eb0623db1c970b2bf",
}


def panels(order):
    check(order in ("forward","reverse"),"K5 menu order")
    return list(PANELS[int(order=="reverse")::2])


def validate(c):
    route=c["key_share"]
    smoke=c["stop"]==8
    p=panels(c["share_order"])
    check(c["action"]=="eval" and c["panels"]==(p[:1] if smoke else p) and c["deterministic"]
          and c["share_version"]==VERSION and c["stop"] in (None,8) and c["start"]==0 and c["stride"]==1
          and c["fields"]==["vis"] and c["micro_eval"]==1 and c["require_cache"]
          and c["adapter"] in INIT and c["init_sha256"]==INIT[c["adapter"]] and c["arch"]=="m512"
          and c["side"]==448 and c["slots"]==[0] and c["ref_k"]==[16] and c["k"]==64 and c["taps"]==[16]
          and route in ("wide","div")
          and c["routes"]==[route+"__"+a for a in (SMOKE if smoke else ARMS)],"K5 scope")
    check(len(c["manifests"])==len(c["panels"]) and
          {Path(f).stem:v for f,v in c["manifests"].items()}=={k:LOCK[k] for k in c["panels"]},
          "K5 O5 manifest")
    check(not any(c.get(k) for k in ("feature","key_access","key_depth","core_context","control",
              "route_k","mass_base","train_mass","selector","bridge","math_lm","pair_mode","pool",
              "spatial","resolution","coordinate_edit","coordinate_cue","tile_views","tile_factor",
              "vision_position","reference_factor","map_factor","rank_transport","readout","auxiliary",
              "pixel_mirror","prefix_distance","scan_order","swap","order","distractors","w2",
              "exchange_labels","context_transfer","context_template","binding_signal","split_signal")),
          "K5 isolated operator")
