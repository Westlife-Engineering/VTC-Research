"""Training-only scoring. Refuse unlocked, reordered, or incomplete maps before reading masks."""
import json
from pathlib import Path
import sys

import numpy as np

from .locks import digest
from .matched_drift import ARMS, PLAN, cpu
from .normal_density_score import compare_groups, estimate, transitions, DRAWS, SEED
from .pixel_audit import save
from .routes_geometry_score import _mask
from .routes_map_extract import panel, SHA
from .routes_map_score import fields


def verified(out):
    lock = json.loads((out/"lock.json").read_bytes())
    assert lock["maps"] == digest(out/"maps.jsonl")
    assert lock["plan"] == digest(out/"plan.md") == PLAN
    assert (lock["manifest"],lock["count"],lock["refs"]) == (SHA,768,120)
    assert set(lock["source"]) == {"matched_drift","routes_geometry","routes_geometry_residual",
                                  "routes_map","routes_map_extract","routes"}
    for k, v in lock["source"].items():
        assert digest(Path(__file__).with_name(k+".py")) == v
    records = [json.loads(x) for x in (out/"maps.jsonl").read_text().splitlines()]
    rows = panel()
    assert len(records) == len(rows) == 768
    byref = {}
    for r, m in zip(rows, records):
        assert (m["view"], m["group"]) == (r["view_id"], r["group_id"])
        assert list(m["maps"]) == list(ARMS)
        assert len(m["ridge"]) == 4 and min(m["ridge"]) > 0
        key = (r["category"],r["camera"])
        item = (r["support_view_ids"][0],m["ref"],m["rsha"])
        assert byref.setdefault(key,item) == item
    assert len(byref) == 120 and len({m["query"] for m in records}) == len(rows)
    assert not {m["query"] for m in records} & {m["ref"] for m in records}
    maps = {name:np.asarray([m["maps"][name] for m in records]) for name in ARMS}
    for m in maps.values():
        assert m.shape == (768,256) and np.isfinite(m).all()
    return rows, maps


def eligible(diff,channel):
    rank = (diff["primary"]>=.005 and channel["primary"]>0
            and min(diff[k] for k in ("k16_tiny","loc_all"))>=-.01)
    spatial = (diff["primary"]>=-.005 and any(
        diff[k]>=.02 and channel[k]>0 for k in ("k16_tiny","loc_all")))
    return dict(ranking=bool(rank), spatial=bool(spatial))


def analyze(rows, maps):
    product = np.asarray([r["category"] for r in rows])
    camera = np.asarray([r["camera"] for r in rows])
    products, ids = np.unique(product,return_inverse=True)
    vis = np.asarray([r["visibility"] for r in rows])
    p, n, h = (vis == name for name in ("visible","normal","invisible"))
    pixels = np.asarray([r["mask_pixels"] for r in rows])
    assert np.array_equal(p,pixels>0)
    small, tiny = p & (pixels<=1048), p & (pixels*400<1024**2)
    assert (len(products),p.sum(),n.sum(),h.sum(),small.sum(),tiny.sum()) == (24,384,192,192,192,295)
    quads = ("upper-left","upper-right","lower-left","lower-right")
    truth = np.array([quads.index(r["loc"]) if ok else -1 for r,ok in zip(rows,p)])
    masks = np.stack([_mask(r) if ok else np.zeros(256) for r,ok in zip(rows,p)])
    cross = np.asarray([sum(i>0 for i in r["quadrant_counts"])>1 if ok else False for r,ok in zip(rows,p)])
    parts = {"all":p,"tiny":tiny,"small":small,"cross":p&cross,"single":p&~cross}
    weights = np.random.default_rng(SEED).multinomial(24, [1./24]*24, size=DRAWS)
    weights = np.vstack([np.ones(24,dtype=int),weights])
    stats, denom, group, changes, curves = {}, {}, [], [], []
    base = fields(maps["wide"])[0] == truth
    for name in ARMS:
        m = maps[name]
        loc, conf = fields(m)
        data = stats[name] = {}
        score = conf["top"]
        order = np.argsort(-m,axis=1,kind="stable")
        assert np.array_equal(score,np.take_along_axis(m,order[:,:2],axis=1).mean(1))
        for subset,neg in (("normal",n),("invisible",h)):
            comp = compare_groups(p,neg,product,camera,score)
            for (a,c),v in comp.items():
                group.append(dict(arm=name,subset=subset,product=a,camera=c,**v))
            pi = np.searchsorted(products, [a for a,c in comp])
            data[subset] = estimate([v["auc"] for v in comp.values()],pi,weights)
            denom[subset] = len(comp),sum(v["pairs"] for v in comp.values()),len(set(pi))
        denom["primary"] = tuple(denom["normal"][i]+denom["invisible"][i] for i in (0,1))+(24,)
        data["primary"] = (data["normal"] + data["invisible"])/2
        for subset,sel in parts.items():
            hit = loc == truth
            key = "loc_"+subset
            data[key] = estimate(hit[sel],ids[sel],weights)
            denom[key] = int(sel.sum()),0,len(set(ids[sel]))
            changes.append(dict(arm=name,subset=subset,metric="loc",**transitions(base,hit,sel)))
        for k in (16,64):
            mass = np.take_along_axis(masks,order[:,:k],axis=1).sum(1)
            if name=="wide" and k==16:
                mass16=mass.copy()
            if name=="wide" and k==64:
                mass64=mass.copy()
            base_mass = mass16 if k==16 else mass64
            for subset,sel in parts.items():
                key=f"k{k}_"+subset
                data[key] = estimate(mass[sel],ids[sel],weights)
                denom[key] = denom["loc_"+subset]
                changes.append(dict(arm=name,subset=subset,metric=f"k{k}_any",
                                    **transitions(base_mass>0,mass>0,sel)))
    for key in stats["held"]:
        for name in ARMS:
            src = stats[name][key]
            delta = stats["held"][key] - src
            lo, hi = np.percentile(delta[1:],[2.5,97.5])
            num, pairs, prod = denom[key]
            curves.append(dict(metric=key,base=name,n=num,pairs=pairs,products=prod,base_value=src[0],
                               held=stats["held"][key][0],delta=delta[0],lo=lo,hi=hi))
    def diff(name):
        return {k:stats["held"][k][0]-v[0] for k,v in stats[name].items()}
    return dict(effects=curves,transitions=changes,by_group=group),eligible(diff("wide"),diff("channel"))


def main(out):
    cpu()
    assert (out/"lock.json").is_file()
    rows, maps = verified(out)
    tables, gates = analyze(rows,maps)
    meta = dict(gates=gates,draws=DRAWS,seed=SEED,plan=PLAN,manifest=SHA,
                lock=digest(out/"lock.json"),source={k:digest(Path(__file__).with_name(k+".py"))
                for k in ("matched_drift_audit","normal_density_score","routes_map_score",
                          "routes_geometry_score","pixel_audit")})
    save(out,tables,meta)
    print(out, digest(out/"summary.json"), gates)


if __name__=="__main__":
    main(Path(sys.argv[1]))
