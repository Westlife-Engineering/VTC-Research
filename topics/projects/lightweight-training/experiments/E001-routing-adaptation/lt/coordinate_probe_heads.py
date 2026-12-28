"""Nuisance directions for later interventions, from the original route-only sample."""
from __future__ import annotations

from functools import lru_cache
import json
from pathlib import Path

import numpy as np
import torch

from . import coordinate_probe as probe
from .locks import digest
from .routes_map_extract import load,panel,SHA
from .routes_map_score import folds

NAMES=("z","h16")
HEADS="f769f0c83b39838747ab8a640c1640fa480331f72135acd902f8484881f5f76e"


def directions(head,means):
    """Dual column j changes only decoded axis j on an unrenormalized unit vector."""
    weight=head[:-1]
    dual=weight@np.linalg.inv(weight.T@weight)
    assert np.allclose(weight.T@dual,np.eye(weight.shape[1]),rtol=0,atol=1e-10)
    info=dict(weight=weight,bias=head[-1],dual=dual,cell_mean=means,unit_mean=means.mean(0))
    xy=probe.coordinates(16)
    for label in ("G","B","L"):
        a=xy[label]
        info["slope_"+label]=means.T@a/(a*a).sum(0)
        info["contrast_"+label]=np.column_stack([means[v>0].mean(0)-means[v<0].mean(0) for v in a.T])
    return info


@lru_cache(maxsize=16)
def load_head(path,sha,name="z",fold=None):
    """Caller pins the published artifact. Return CPU float64 arrays, never infer a sample's fold."""
    if name not in NAMES or (fold is not None and (type(fold)!=int or fold not in range(4))):
        raise ValueError("invalid name or held product fold")
    if digest(Path(path))!=sha:
        raise ValueError("wrong coordinate package")
    prefix=name+("_all_" if fold is None else f"_fold{fold}_")
    with np.load(path,allow_pickle=False) as store:
        if str(store["manifest"])!=SHA or str(store["probe"])!=HEADS:
            raise ValueError("wrong exposure")
        result={key[len(prefix):]:store[key] for key in store if key.startswith(prefix)}
    d,t=(3584,2) if name=="z" else (1280,4)
    assert result["weight"].shape==result["dual"].shape==(d,t)
    assert result["bias"].shape==(t,) and result["cell_mean"].shape==(256,d)
    assert all(np.isfinite(v).all() for v in result.values())
    return result


@torch.no_grad()
def export(out):
    probe.cpu()
    lock=json.loads((out/"train.json").read_text())
    assert lock["source"]==digest(Path(probe.__file__)) and lock["manifest"]==SHA
    assert lock["plan"]==probe.PLAN and digest(out/"heads.npz")==lock["heads"]==HEADS
    assert lock["train"]==digest(out/"train.jsonl")
    rows=panel()
    fold=folds(rows)
    selected=probe.sample([r["category"] for r in rows])
    checked={s["group"]:s for s in (json.loads(line) for line in (out/"train.jsonl").read_text().splitlines())}
    assert len(checked)==len(rows)
    xy=torch.from_numpy(probe.coordinates(16)["G"])
    orient=torch.tensor([[-1,-1],[1,-1],[-1,1],[1,1]],dtype=torch.float64)
    grams,cross,centers=({name:[] for name in NAMES} for _ in range(3))
    for f in range(4):
        subset=np.flatnonzero(fold==f)
        feat={name:[] for name in NAMES}
        for i in subset:
            row=rows[i]
            data,key,sha=load(row["view_id"],row["image_sha256"])
            idx=torch.from_numpy(selected[i])
            assert checked[row["group_id"]]==dict(group=row["group_id"],fold=f,key=key,sha=sha,indices=idx.tolist())
            feat["z"].append(data["z"][idx//4])
            feat["h16"].append(data["h16"].flatten(0,1)[idx])
        idx=torch.from_numpy(selected[subset].ravel())
        assert (torch.bincount(idx//4)==24).all()
        for name in NAMES:
            x=probe.design(torch.cat(feat[name])).double()
            y=xy[idx//4]
            if name=="h16":
                y=torch.cat((y,orient[idx%4]),dim=1)
            grams[name].append(x.T@x)
            cross[name].append(x.T@y)
            centers[name].append(x[idx.argsort(stable=True),:-1].reshape(256,24,-1).mean(1).numpy())
            del x
        print("verified route fold",f,flush=True)
    values=dict(manifest=np.array(SHA),probe=np.array(HEADS))
    errors={}
    with np.load(out/"heads.npz",allow_pickle=False) as old:
        for name in NAMES:
            for f in (0,1,2,3,None):
                coef=probe.fit(grams[name],cross[name],f).numpy()
                prefix=name+("_all_" if f is None else f"_fold{f}_")
                if f is not None:
                    errors[prefix]=float(abs(coef-old[f"{name}{f}"]).max())
                    assert errors[prefix]<1e-9
                    coef=old[f"{name}{f}"]
                means=np.mean([x for i,x in enumerate(centers[name]) if i!=f],axis=0)
                values.update({prefix+k:v for k,v in directions(coef,means).items()})
            grams[name].clear()
    path=out/"coordinate_heads.npz"
    with path.open("xb") as stream:
        np.savez(stream,**values)
    sha=digest(path)
    for name in NAMES:
        for f in (0,1,2,3,None):
            load_head(path,sha,name,f)
    record=dict(train=digest(out/"train.json"),source=digest(Path(__file__)),package=sha,
                errors=errors,full_n=24576,fold_n=18432)
    with (out/"export.json").open("x") as stream:
        print(json.dumps(record,indent=2),file=stream)
    print(record)


if __name__=="__main__":
    import sys
    export(Path(sys.argv[1]))
