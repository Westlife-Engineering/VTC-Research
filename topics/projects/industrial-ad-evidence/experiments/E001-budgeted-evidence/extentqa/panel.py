"""PG00. Pair masks by area, using independently checked pixel support."""
from collections import Counter, defaultdict
from itertools import permutations, zip_longest
import json

from common import OUT, expired, parent_file, read_jsonl, save, sha
from multitask.panel import rgb
from scorecard import parents, table


def match(rows):
    edges = []
    for a,b in permutations(rows,2):
        if (a["width"],a["height"])!=(b["width"],b["height"]) or a["pixels"] < 3*b["pixels"]:
            continue
        axis = max("xy",key=lambda k:abs(a[k]-b[k]))
        if abs(a[axis]-b[axis]) < .15:
            continue
        uid = sha(("PG/"+a["id"]+"/"+b["id"]).encode())
        edges.append(dict(uid=uid,category=a["category"],defect=a["defect"],items=[a,b],
                          axis=axis,high=a[axis]>b[axis],ratio=a["pixels"]/b["pixels"]))
    used = set()
    for d in sorted(edges,key=lambda d:(-d["items"][1]["frac"],-d["ratio"],d["uid"])):
        keys = {r["sha256"] for r in d["items"]}
        if not keys & used:
            used.update(keys)
            yield d


def main():
    ids = parents()
    pool = defaultdict(list)
    for r in read_jsonl(parent_file(ids[0],"audit.jsonl")):
        if r["ok"]:
            pool[r["category"],r["defect"]].append(r)
    products = defaultdict(list)
    for (c,t),rows in sorted(pool.items()):
        for d in match(rows):
            products[c].append(d)
    summary = []
    for c,g in products.items():
        g.sort(key=lambda d:d["uid"])
        for i,d in enumerate(g):
            d["part"]="pilot" if i<2 else "rest"
        summary.append(dict(product=c,n=len(g),pilot=min(2,len(g)),high=sum(d["high"] for d in g),
                            horizontal=sum(d["axis"]=="x" for d in g),types=" ".join(sorted({d["defect"] for d in g}))))
    data = [d for group in zip_longest(*products.values()) for d in group if d]
    assert len({d["uid"] for d in data})==len(data)
    pixels = set()
    with (OUT/"pairs.jsonl").open("x") as f:
        for d in data:
            expired()
            for r in d["items"]:
                im = rgb(r)
                assert im.size==(r["width"],r["height"])
                pixels.add(sha(im.tobytes()))
            print(json.dumps(d,allow_nan=False),file=f)
    assert len(pixels)==2*len(data)
    table("counts.csv",summary)
    save("summary.json",dict(inputs=ids,n=len(data),parts=Counter(d["part"] for d in data),
                            high=sum(d["high"] for d in data),axis=Counter(d["axis"] for d in data)))

if __name__=="__main__":
    main()
