"""Z1. Identical physical positions, alternative within-window encodings."""
import argparse
from itertools import product
from pathlib import Path
import csv
import numpy as np

from .config import digest
from .inc_account import table
from . import inc_group_stats as joint
from .inc_label_stats import CODES,MENU,ROLE,binary_filter,graph,load
from .inc_strength import checked
from .inc_stats import bootstrap
from .runlog import write_json

ARMS = ("SS","pixel","patch","tile","roll")
POLICIES = {a:(a,) for a in ARMS}
COMPARE = [(a,"SS") for a in ARMS[1:]]+[("pixel",a) for a in ARMS[2:]]


def dataset(root):
    data,items,by,h = load(root)
    edges = graph(items,by,binary_filter(root,h))
    obs = {}
    with checked(root/"summary/zoom-design","cases.csv",h).open() as f:
        design = {z["view_id"]+"::type":z for z in csv.DictReader(f)}
    seen = set()
    with checked(root/"summary/zoom-read","features.csv",h).open() as f:
        for z in csv.DictReader(f):
            key = z["question_id"],z["arm"]
            x = design[key[0]]
            assert key not in seen
            assert all(z[k]==x[k] for k in ("top","left","peak","n_window","singleton"))
            seen.add(key)
    assert len(design)==720 and seen==set(product(design,ARMS))
    with checked(root/"summary/zoom-read","cases.csv",h).open() as f:
        for z in csv.DictReader(f):
            key = m,a,b,i,s = tuple(z[k] for k in ("model","arm","menu","pair_id","role"))
            assert key not in obs and z["question_id"] in design
            prev = data[m,"SS",b,i,s]
            assert all(prev[k]==z[k] for k in ("product","camera","code","bin","batch","question_id",
                                                "truth_letter","truth","menu_pair_id"))
            assert z["pair_id"]==design[z["question_id"]]["pair_id"]
            p = np.array([float(z["logp_"+k]) for k in CODES])
            assert abs(np.exp(p).sum()-1.) < 1.e-8
            j = CODES.index(z["code"])
            assert int(z["correct"])==int(z["actual"]==z["truth"])
            assert int(z["rank1"])==int(p[j]>np.delete(p,j).max())
            if a=="SS":
                assert np.array_equal(p,prev["p"]) and all(z[k]==prev[k] for k in
                      ("actual","correct","rank1","gate","letter","bf16_tie","library","library_changed"))
            obs[key] = dict(z,p=p)
    assert set(obs)==set(product(["qwen"],ARMS,MENU,items,ROLE))
    return obs,items,edges,design,h


def describe(data,items,design):
    strata = []
    for s in ROLE:
        for i in sorted(items):
            def rec(a,m):
                return data["qwen",a,m,i,s]
            z = design[rec("SS","base")["question_id"]]
            sub = [z["bin"],"hit="+z["hit"],"cut="+z["cut"],"mixed="+z["mixed"]] if s=="V" else []
            sub += ["clamped="+z["clamped"]]
            for arm in ARMS:
                marks = [joint.one(rec(arm,m))[None] for m in MENU]
                vals = joint.menus(*marks,s)[0]
                for label in sub:
                    strata.append((s,arm,label,vals))
    totals = []
    for s,arm,label in sorted(set(k[:3] for k in strata)):
        mat = np.stack([z[-1] for z in strata if z[:3]==(s,arm,label)])
        totals.append(dict(role=s,arm=arm,subset=label,n=len(mat),
                   **{k:(v.sum() if k in joint.FLAGS else v.mean()) for k,v in zip(joint.FIELD,mat.T)}))
    return totals


def run(root,out):
    assert not out.exists()
    data,items,edges,design,h = dataset(root)
    draws = bootstrap(18,4000,42)
    result = joint.per_image(data,items,"qwen",draws,POLICIES,COMPARE,ARMS,ARMS)
    result.update(joint.paired(data,edges,"qwen",draws,POLICIES,COMPARE))
    result["strata"] = describe(data,items,design)
    out.mkdir()
    for k,z in result.items():
        if z:
            table(out/(k+".csv"),z)
    write_json(out/"audit.json",dict(root=str(root),inputs=h,code=digest(__file__),common=digest(joint.__file__),
              sha={f.name:digest(f) for f in out.glob("*.csv")},
              seed=42,draws=4000,arms=ARMS,
              note="Frozen SS route on the 24 cells. Unconditional joint success in both menus. "
                   "N concrete is a harm in either menu. V-N margin uses the V code in both images."))
    print({k:len(z) for k,z in result.items()})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    run(**vars(p.parse_args()))
