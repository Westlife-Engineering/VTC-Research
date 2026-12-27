"""PL00: select near-linear single-component masks without looking at model predictions."""
from collections import Counter
from pathlib import Path
import json

import cv2
import numpy as np

from common import OUT, expired, parent_file, read_jsonl, save, sha
from extentqa.inventory import mask
from multitask.panel import rgb
from scorecard import parents, table

SIDE = 392
WORDS = ("horizontal", "falling", "vertical", "rising")


def points(r):
    x, digest = mask(Path(r["masks"][0]))
    assert digest == r["digests"][0] and x.shape == (r["height"], r["width"])
    y, x = np.nonzero(x)
    assert len(y) == r["pixels"]
    return (np.column_stack((x,y)) + .5) * (SIDE / np.array([r["width"],r["height"]])) - .5


def angle(vector):
    return float(np.degrees(np.arctan2(vector[1], vector[0])) % 180)


def delta(a,b):
    return abs((a-b+90) % 180 - 90)


def geometry(x):
    c = x.mean(axis=0)
    val, vec = np.linalg.eigh(np.cov(x.T))
    u = vec[:,1]
    low, high = np.quantile((x-c) @ u, [.02,.98])
    ends = c + np.outer([low,high],u)
    a = angle(u)
    k = int((a + 22.5)//45) % 4
    return dict(ends=ends.tolist(), degree=a, ratio=float(np.sqrt(val[1]/max(val[0],1e-12))),
                length=float(high-low), word=WORDS[k], offset=delta(a,45*k))


def main():
    cv2.setNumThreads(1)
    ids = parents()
    records = [r for r in read_jsonl(parent_file(ids[0],"audit.jsonl")) if r["ok"]]
    assert len(records) == len({r["id"] for r in records}) == 471
    order = Counter()
    audit = Counter()
    pool = []
    for r in records:
        expired()
        if r["n"] != 1 or r["frame"]:
            continue
        audit["single"] += 1
        g = geometry(points(r))
        if g["ratio"] < 4 or g["length"] < 64:
            continue
        audit["elongated"] += 1
        if g["offset"] <= 17.5:
            pool.append(dict(r,**g))
    for r in sorted(pool,key=lambda d:(-d["ratio"],d["id"])):
        r["rank"] = order[r["category"]]
        order[r["category"]] += 1
    pool.sort(key=lambda r:(r["rank"],-r["ratio"],r["id"]))
    chosen = pool[:24]
    with (OUT/"panel.jsonl").open("x") as f:
        for r in chosen:
            im = rgb(r)
            assert im.size == (r["width"],r["height"])
            r["rgb"] = sha(im.tobytes())
            print(json.dumps(r,allow_nan=False),file=f)
    assert len(chosen) == len({r["rgb"] for r in chosen})
    table("panel.csv",[{k:r[k] for k in ("category","defect","rank","ratio","length","word","degree","frac")} for r in chosen])
    save("summary.json",dict(inputs=ids,source=len(records),counts=audit,eligible=order,n=len(chosen),
                             types=Counter(r["category"] for r in chosen),words=Counter(r["word"] for r in chosen)))


if __name__=="__main__":
    main()
