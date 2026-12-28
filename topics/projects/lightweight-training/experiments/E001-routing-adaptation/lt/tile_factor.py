"""Z3. Separate query selection, merger content and E1 profile at a fixed reference."""
import torch

from .tile_views import TileHost
from .routes import Routes
from .host import make_slots
from .evidence import add_evidence
from .score_io import check

VERSION="tile-factor-v1"
ROLES=("selection","merger","map")
NAMES=tuple(f"tile_{i:03b}" for i in range(8))


def policy(name, m):
    check(name in NAMES and (m or name.endswith("0")), "invalid Z3 deployment")
    return tuple(int(i) for i in name[-3:])


def validate(c):
    check(c.get("tile_factor")==VERSION and c["action"]=="eval" and c["require_cache"] and
          c["start"]==0 and c["stop"] is None and c["stride"]==1 and c["side"]==448 and
          c["taps"]==[16] and c["k"]==64 and c["slots"]==[0] and c["ref_k"]==[16] and
          c["panels"]==["dev1","dev2"] and c["micro_eval"]==4 and
          c["fields"]==["vis","type","loc","binding"] and c.get("feature") in (None,"map")
          and c["arch"]=="m512" and c["adapter"]=="z3_"+("e1_map" if c.get("feature") else "m512"),
          "Z3 requires B4 448 first-support frozen comparison")
    check(not any(c.get(k) for k in ("control","key_access","prefix_distance","bridge","tile_views",
                   "resolution","route_k","map_factor","reference_factor","rank_transport","math_lm",
                   "pixel_mirror","scan_order","mass_base","spatial","pool","selector","distractors")),
          "Z3 may not mix other perturbations")
    check(len(set(c["routes"]))==len(c["routes"])>0,"Z3 requires distinct routes")
    for n in c["routes"]:
        policy(n,c.get("feature"))


class TileFactorHost(TileHost):
    def __init__(self,host):
        super().__init__(host,"WW")

    def trace(self,row):
        w=super().trace(row)
        t=TileHost(self.host,"TW").trace(row)
        assert w["reference"]==t["reference"]
        return dict(version=VERSION,language_grid=w["language_grid"],reference=w["reference"],
                    whole=w["query"],tile=t["query"],roles=ROLES)

    def images(self,row,slots=(0,),*,cache=True,must_hit=True):
        check(tuple(slots)==(0,) and cache and must_hit,"Z3 never builds caches")
        ref,query=self._images(row)
        refdata=self._features(*ref,True)
        a=Routes(self._features(*query,True),[refdata])
        b=Routes(self._features(*query[:3],"tile",True),[refdata])
        a.tiled=b
        return a


@torch.no_grad()
def factor(routes, name, k, c):
    validate(c)
    check(name in c["routes"] and k==64,"wrong active Z3 route")
    a,b=routes,routes.tiled
    check(a.refs[0] is b.refs[0] and a.hw==b.hw==(16,16),"Z3 reference mismatch")
    sel,z,profile=policy(name,c.get("feature"))
    choices=(a,b)
    slots=make_slots(choices[sel],"wide",k,c["ref_k"])
    slot=slots[-1]
    idx=slot["idx"]
    slot["z"]=choices[z].z[idx]
    check(len(idx)==k and idx.tolist()==sorted(set(idx.tolist())),"Z3 index order")
    assert "selected_wide" not in slot["meta"]
    if c.get("feature"):
        add_evidence(choices[profile],slot,"map")
    slot["meta"].update(tile_factor=dict(selection=sel,merger=z,
                       map=profile if c.get("feature") else None,
                       selection_scores=[choices[sel].wide[i] for i in idx.tolist()],
                       map_field=choices[profile].wide if c.get("feature") else None))
    return slots
