"""PY00. Six cells per panel make both kinds of change necessary."""
from collections import Counter, defaultdict
from itertools import combinations, zip_longest
import json

from common import OUT, expired, parent_file, read_jsonl, save, sha
from multitask.panel import rgb
from scorecard import parents, table

SIDE = 336


def span(r, turn):
    l, t, x, y = r["bounds"]
    return SIDE * ((y-t)/r["height"] if turn else (x-l)/r["width"])


def group(rs, turn):
    items = sorted(rs, key=lambda r: span(r,turn))
    sizes = [span(r,turn) for r in items]
    bars = [int((a+b)*.5+.5) for a,b in zip(sizes,sizes[1:])]
    gaps = [abs(x-b) for x in sizes for b in bars]
    ratio = min(max(x,b)/min(x,b) for x in sizes for b in bars if min(x,b)>0)
    if min(gaps)<8 or ratio<1.2:
        return
    uid = sha(("/".join([str(turn)]+[r["id"] for r in items])).encode())
    return dict(uid=uid,category=items[0]["category"],defect=items[0]["defect"],turn=turn,
                items=items,sizes=sizes,bars=bars,gap=min(gaps),ratio=ratio)


def key(g):
    return -g["gap"],-g["ratio"],g["uid"]


def main():
    ids = parents()
    rows = [r for r in read_jsonl(parent_file(ids[0],"audit.jsonl")) if r["ok"]]
    assert len(rows)==len({r["id"] for r in rows})==471
    bins = defaultdict(list)
    for r in rows:
        if r["n"]==1 and not r["frame"]:
            bins[r["category"],r["defect"],r["width"],r["height"]].append(r)
    possible = []
    for rs in bins.values():
        expired()
        for tri in combinations(rs,3):
            for turn in (0,1):
                g = group(tri,turn)
                if g:
                    possible.append(g)
    keep = defaultdict(list)
    used = set()
    for g in sorted(possible,key=key):
        hashes = {r["sha256"] for r in g["items"]}
        if len(hashes)==3 and hashes.isdisjoint(used):
            keep[g["category"]].append(g)
            used.update(hashes)
    panels = [g for layer in zip_longest(*keep.values()) for g in sorted(filter(None,layer),key=key)][:15]
    pix = set()
    with (OUT/"panel.jsonl").open("x") as f:
        for g in panels:
            for r in g["items"]:
                im = rgb(r)
                assert im.size==(r["width"],r["height"])
                pix.add(sha(im.tobytes()))
            print(json.dumps(g,allow_nan=False),file=f)
    assert len(pix)==3*len(panels)
    if panels:
        table("panel.csv",[dict(product=g["category"],defect=g["defect"],turn=g["turn"],gap=g["gap"],
             ratio=g["ratio"],s=g["sizes"][0],short=g["bars"][0],m=g["sizes"][1],
             long=g["bars"][1],l=g["sizes"][2]) for g in panels])
    save("summary.json",dict(inputs=ids,source=len(rows),single=sum(map(len,bins.values())),
         possible=len(possible),eligible={k:len(v) for k,v in keep.items()},n=len(panels),
         products=Counter(g["category"] for g in panels)))


if __name__=="__main__":
    main()
