"""OM00. Three literal coordinates and strict whole-box answers, without access to predictions."""
from collections import Counter
import json

from amend.panel import SETS,select,queries
from common import OUT,expired,save,parent_file,read_jsonl,sha
from multitask.release import load,BOX
from scorecard import parents,read,table

LINES = (25,50,75)
BAND = .02


def answers(l,h):
    assert 0<=l<h<=1
    return [0 if h<=v/100-BAND else 1 if l>=v/100+BAND else -1 for v in LINES]


def coordinates(uid):
    labels = {t["ticket"]:t for t in select(read(uid)["inputs"][0])}
    targets = load("mmad_bbox.json",BOX)
    out = []
    for q in queries(uid):
        expired()
        t = labels.pop(q["ticket"])
        b = targets[t["uid"]]
        rect, = b["gt_boxes"]
        j = "xy".index(t["axis"])
        width = (b["width"],b["height"])[j]
        l,h = rect[j]/width,rect[j+2]/width
        a = answers(l,h)
        assert a[1]==t["where"]
        out.append(dict(ticket=t["ticket"],category=t["category"],kind=t["defect"],axis=t["axis"],
                 replicate=t["order"],lo=l,hi=h,center=(h+l)*50,sides=a))
    assert not labels and len(out)==72
    return out


def locate(uid):
    h = read(uid)
    src = parent_file(uid,"labels.jsonl")
    assert h["lines"]==list(LINES) and h["exclusion"]==BAND and h["labels"]==sha(src.read_bytes())
    return read_jsonl(src)


def explore(data):
    rows,bins = [],[]
    for group in ("all","x","y",*SETS):
        r = [u for u in data if group in ("all",u["axis"],u["category"])]
        for j,line in enumerate(LINES):
            g = [u for u in r if u["sides"][j]>=0]
            n = len(g)
            yes = sum(u["sides"][j] for u in g)
            same = sum(u["sides"][j]==u["sides"][1] for u in g)
            by_type = Counter((u["category"],u["sides"][j]) for u in g)
            rows.append(dict(group=group,line=line,photos=len(r),clear=n,skip=len(r)-n,first=n-yes,second=yes,
                majority=max(yes,n-yes),product_majority=sum(max(by_type[c,0],by_type[c,1]) for c in SETS),
                same=same,switch=n-same))
        all_ = Counter("".join("01-"[j] for j in t["sides"]) for t in r)
        for label,n in sorted(all_.items()):
            bins.append(dict(group=group,sequence="s"+label,n=n))
    return rows,bins


def main():
    ids = parents()
    data = coordinates(ids[0])
    p = OUT/"labels.jsonl"
    with p.open("x") as f:
        for r in data:
            print(json.dumps(r,separators=(",",":")),file=f)
    rows,bins = explore(data)
    table("scope.csv",rows)
    table("types.csv",bins)
    save("summary.json",dict(inputs=ids,n=len(data),labels=sha(p.read_bytes()),lines=LINES,exclusion=BAND))


if __name__=="__main__":
    main()
