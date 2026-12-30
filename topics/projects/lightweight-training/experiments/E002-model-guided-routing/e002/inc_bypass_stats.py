"""Z3. Cost and quality of bypassing the local window blocks. CPU only."""
import argparse
from collections import defaultdict
from pathlib import Path
import shlex
import sys

import numpy as np

from . import inc_bypass_check as check, inc_regrid_stats as grid
from .config import digest
from .inc_account import table
from .inc_fuse import require
from .runlog import write_json

CONTRASTS = (("b","s"),("c","b"),("c","d"),("c","i"))
DOSE = (tuple(f"h{k}_"+t for k in (8,16) for t in check.DOSE) +
        tuple(k+"_vs_a_"+v for k in ("h16","h24","z") for v in ("changed_rows","relative_l2")))
CASE_DOSE = tuple(f"h{k}_"+t for k in (8,16) for t in
                  ("relative_l2","update_relative_l2","detail_relative_l2"))


def costs(rows,pairs):
    """Cost per image, counting each distinct reference once in each mode."""
    seen, groups = set(), defaultdict(dict)
    fields = (*DOSE, "patch", "block_rows", "blocks", "merger", "layer_inputs")
    for z in rows:
        s,m,i,role = (z[k] for k in ("support","mode","pair_id","role"))
        key = s,m,i,role
        require(s in grid.SUPPORTS and m in check.MODES and key not in seen and role in grid.audit.SIDES and
                z["view_id"] == pairs[i][role]["view_id"] and z["support_view"] == pairs[i]["support"][s]
                and z["arm"] == grid.name(s,m) == check.name(s,m), "bypass cost identity")
        seen.add(key)
        for prefix, label, view in (("query_",role,z["view_id"]), ("ref_","reference",z["support_view"])):
            x = {k:float(z[prefix+k]) for k in fields}
            require(np.isfinite(list(x.values())).all() and groups[s,m,label].setdefault(view,x)==x and
                    x["layer_inputs"] == 18*2304+14*check.ROWS[m] and
                    x["blocks"] == (18 if m=="i" else 32) and
                    x["patch"] == x["merger"] == 2304 and x["block_rows"] == check.ROWS[m],
                    "bypass reference, depth, or shape")
    require(len(seen) == len(pairs)*2*len(check.MODES)*len(grid.SUPPORTS), "incomplete costs")
    out = []
    for (s,m,label),by in sorted(groups.items()):
        row = dict(support=s,mode=m,arm=grid.name(s,m),role=label,n=len(by))
        for k in fields:
            v = np.array([r[k] for r in by.values()])
            row[k], row[k+"_min"], row[k+"_max"] = v.mean(), v.min(), v.max()
        out.append(row)
    return out


def run(root,out):
    require(__debug__ and not out.exists() and out.parent==root/"summary","new private destination")
    hashes,data,old,stats = grid.load(root,study="bypass",grids=check.MODES,cost_builder=costs,dose_fields=CASE_DOSE)
    records = grid.summarize(data,old,stats,grids=check.MODES,contrasts=CONTRASTS)
    out.mkdir()
    for name,rows in records.items():
        table(out/(name+".csv"),rows)
    passed = {m:all(z["passed"] for z in records["decision"] if z["mode"]==m) for m in check.MODES[1:]}
    write_json(out/"audit.json",dict(command=shlex.join(sys.orig_argv),manifest=grid.X_MANIFEST,inputs=hashes,
        sha={f.name:digest(f) for f in sorted(out.glob("*.csv"))},
        modules={str(p):digest(p) for p in (__file__,check.__file__,grid.__file__,grid.stats.__file__,
                                            grid.camera.__file__,grid.audit.__file__,grid.geom.__file__)},
        draws=grid.DRAWS,seed=grid.SEED,contrasts=CONTRASTS,point_criteria_both_supports=passed,
        primary="Same decision and leave-product-out calibration as Z2. Tiny uses all other normal calibration units.",
        cost="Reference views once per support and mode. H8/H16 dose at the two intervention entries. "
             "Counts exclude projection and merger. Block_rows is per intervened block (14 blocks). "
             "Inputs and packed anchors return to their full-resolution original layout at each global block."))
    print(out,{k:len(v) for k,v in records.items()},passed)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    run(a.root.resolve(strict=True), a.out.resolve())
