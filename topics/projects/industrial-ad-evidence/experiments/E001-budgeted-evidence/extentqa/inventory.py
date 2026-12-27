"""PG00: audit masks attached to the development photographs and the independently packaged ground truth."""
from collections import Counter
from pathlib import Path
import json
import cv2
import numpy as np

from common import OUT, expired, parent_file, read_jsonl, save, sha
from multitask.release import D, load, BOX, manifest
from scorecard import parents, table


def mask(path):
    raw = path.read_bytes()
    x = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_UNCHANGED)
    if x.ndim == 3:
        assert (x == x[:,:,:1]).all()
        x = x[:,:,0]
    return x, sha(raw)


def geometry(x):
    binary = (x > 0).astype('uint8')
    h,w = x.shape
    n, _, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    total = int(binary.sum())
    assert total > 0 and total == int(stats[1:,4].sum())
    j = int(np.argmax(stats[1:,4]))+1
    yy,xx = np.nonzero(binary)
    l,t,r,b = int(xx.min()),int(yy.min()),int(xx.max())+1,int(yy.max())+1
    return dict(n=n-1, frac=total/(h*w), pixels=total, share=int(stats[j,4])/total,
                x=float((xx.mean()+.5)/w), y=float((yy.mean()+.5)/h), width=w,height=h,
                bounds=[l,t,r,b], frame=(l==0 or t==0 or r==w or b==h))


def main():
    cv2.setNumThreads(1)
    ids = parents()
    old = read_jsonl(parent_file(ids[0], "candidates.jsonl"))
    source = [r for r in manifest() if r["source"]=="MVTec-AD" and r["status"]=="abnormal"]
    boxes = load("mmad_bbox.json", BOX)
    out, audit = [], Counter()
    for a,r in zip(old, source, strict=True):
        expired()
        assert a["id"]==r["id"] and a["digest"]==r["sha256"]
        name = Path(r["id"]).stem + "_mask.png"
        paths = [D/"images"/f/a["category"]/s/a["type"]/name
                 for f,s in [("DS-MVTec","mask"),("MVTec-AD","ground_truth")]]
        if not all(p.is_file() for p in paths):
            audit["absent"] += 1
            continue
        x, dig = mask(paths[0])
        y, orig = mask(paths[1])
        b = boxes[r["id"]]
        if x.shape != (b["height"],b["width"]) or x.shape!=y.shape:
            audit["shape"] += 1
            continue
        g = geometry(x)
        same = np.array_equal(x>0,y>0)
        binary = bool(((x==0)|(x==x.max())).all() and ((y==0)|(y==y.max())).all())
        audit[f"max={x.max()},{y.max()}"] += 1
        delta = int(np.abs(np.asarray(b["gt_boxes"][0])-g["bounds"]).max()) if a["boxes"]==1 else -1
        ok = g["share"]>=.95 and g["frac"]>=.0008 and same and binary and 0<=delta<=1
        audit[str((same,binary,a["boxes"]==1,0<=delta<=1,ok))] += 1
        out.append(dict(id=r["id"],category=a["category"],defect=a["type"],sha256=r["sha256"],image=r["image"],
                        masks=list(map(str,paths)),digests=[dig,orig],same=same,binary=binary,delta=delta,
                        ok=ok, **g))
    with (OUT/"audit.jsonl").open("x") as f:
        for d in out:
            print(json.dumps(d,allow_nan=False),file=f)
    table("available.csv",[dict(product=c,n=len(rs),ok=sum(d["ok"] for d in rs))
          for c in sorted({d["category"] for d in out}) if (rs:=[d for d in out if d["category"]==c])])
    save("summary.json",dict(inputs=ids,n=len(source),counts=audit,ok=sum(d["ok"] for d in out)))

if __name__=="__main__":
    main()
