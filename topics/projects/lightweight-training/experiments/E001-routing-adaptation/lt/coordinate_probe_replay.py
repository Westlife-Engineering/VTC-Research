"""Apply frozen whole-only heads to exactly the Z2 registered query tensors."""
from __future__ import annotations

import csv
from hashlib import sha256
import json
from pathlib import Path
import resource

import numpy as np
import torch

from . import coordinate_probe as probe,tile_views as tiles
from .data import load_rows
from .locks import ROOT,digest
from .resolution import pool_groups
from .routes_map_score import folds

AUDIT=ROOT/"scores/tile-audit-20261228T015819Z-gpu41-2b0b9381-aa44-49fc-a6a5-2f0374d96aa0"
SUMMARY="9bfa263d755fc49462abed1280a402cd2c2cb2e5ebd06091b4f0af544cde8e0c"
HEADS="f769f0c83b39838747ab8a640c1640fa480331f72135acd902f8484881f5f76e"


def registered():
    assert digest(AUDIT/"summary.json")==SUMMARY
    s=json.loads((AUDIT/"summary.json").read_text())
    assert s["outputs"]["cache.csv"]==digest(AUDIT/"cache.csv")
    jobs={}
    for r in s["runs"]:
        if not r["label"].startswith("Z2-"):
            continue
        reg=Path(__file__).parents[1]/"results"/"runs"/(r["run_id"]+".json")
        a=json.loads(reg.read_text())
        assert a["status"]=="passed" and a["label"]==r["label"] and r["labels"]==["dev1","dev2"]
        assert a["evidence"][0]["sha256"]==r["hashes"]["evidence.json"]==digest(Path(a["evidence"][0]["uri"]))
        assert r["label"] not in jobs
        jobs[r["label"]]=digest(reg)
    assert set(jobs)=={f"Z2-{q}-{a}" for q in ("WW","WT","TW","TT") for a in ("m512","e1_map")}
    with (AUDIT/"cache.csv").open() as stream:
        cache=[r for r in csv.DictReader(stream) if r["role"]=="query"]
    rows=[]
    for p,f in zip(("dev1","dev2"),s["files"][:2],strict=True):
        path=ROOT/"manifests"/(p+".jsonl")
        assert f["path"]==str(path) and f["sha256"]==digest(path) and f["rows"]==192
        part=load_rows(path)
        assert len(part)==192 and all(r["role"]=="design" for r in part)
        rows.extend(part)
    by_view={c["view_id"]:c for c in cache}
    assert len(cache)==len(by_view)==len({r["group_id"] for r in rows})==384
    assert set(by_view)=={r["view_id"] for r in rows}
    return rows,by_view,jobs


def features(row,mode,info):
    image=row["image_sha256"]
    assert info["image_sha256"]==image
    key=tiles.cache_key(row["view_id"],image,mode)
    ident=tiles._ident(key)
    assert info[mode+"_key"]==ident
    base=ROOT/"cache/vision-448"
    path=(base if mode=="whole" else base/tiles.VERSION)/(ident+".pt")
    item=tiles._read(path,key,ident)
    if mode=="tile":
        assert item["native_rgb_sha256"]==item["rgb_sha256"]==info["rgb_sha256"]
    data=item["data"]
    for attr in ("z","h16"):
        signature=sha256(data[attr].contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()
        assert info[mode+"_"+attr]==signature
    return data


def apply(data,wz,wh):
    pool=data["z"][torch.tensor(pool_groups(448,64))].float().mean(1).bfloat16()
    return dict(z=probe.design(data["z"]).double()@wz,
                pool=probe.design(pool).double()@wz,
                h16=probe.design(data["h16"].flatten(0,1)).double()@wh)


@torch.no_grad()
def replay(out):
    probe.cpu()
    lock=json.loads((out/"train.json").read_text())
    assert lock["source"]==digest(Path(probe.__file__)) and lock["manifest"]==probe.SHA
    assert digest(out/"plan.md")==lock["plan"]==probe.PLAN
    assert digest(out/"heads.npz")==lock["heads"]==HEADS and digest(out/"train.jsonl")==lock["train"]
    train=[json.loads(line) for line in (out/"train.jsonl").read_text().splitlines()]
    rows,cache,jobs=registered()
    assert len({r["group"] for r in train})==768
    assert {r["group"] for r in train}.isdisjoint(r["group_id"] for r in rows)
    assert {r["key"] for r in train}.isdisjoint(c["whole_key"] for c in cache.values())
    which=folds(rows)
    with np.load(out/"heads.npz",allow_pickle=False) as data:
        heads={name:torch.from_numpy(data[name]) for name in data}
    raw={k:[] for k in ("z","h16","pool")}
    with (out/"queries.jsonl").open("x") as stream:
        for i,(r,f) in enumerate(zip(rows,which,strict=True)):
            assert f==lock["folds"][r["category"]]
            info=cache[r["view_id"]]
            pred=[apply(features(r,m,info),heads[f"z{f}"],heads[f"h16{f}"]) for m in ("whole","tile")]
            for key in raw:
                raw[key].append(torch.stack([p[key] for p in pred]).numpy())
            print(json.dumps(dict(group=r["group_id"],view=r["view_id"],category=r["category"],
                                  state=r["visibility"],panel="dev1" if i<192 else "dev2",fold=int(f),
                                  whole=info["whole_key"],tile=info["tile_key"])),file=stream)
            if i%96==0:
                print(i,flush=True)
    with (out/"coords.npz").open("xb") as stream:
        np.savez(stream,**{k:np.stack(v) for k,v in raw.items()})
    meta=dict(path=str(AUDIT),audit=SUMMARY,jobs=jobs,source=digest(Path(__file__)),
              train=digest(out/"train.json"),outputs={f:digest(out/f) for f in ("queries.jsonl","coords.npz")},
              rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    with (out/"replay.json").open("x") as stream:
        print(json.dumps(meta,indent=2),file=stream)
    print("verified",len(rows),meta["outputs"],"rss_kib",meta["rss_kib"])


if __name__=="__main__":
    import sys
    replay(Path(sys.argv[1]))
