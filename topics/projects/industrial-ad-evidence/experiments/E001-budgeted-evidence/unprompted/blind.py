"""OJ01a. One response can be reused across photos and arms. Expose only category and unedited text."""
from collections import Counter
import json

from common import OUT,expired,parent_file,read_jsonl,save,sha
from scorecard import parents,read
from unprompted.lock import ARMS,ORDER,LIMIT,SEED,jobs


def collect(ids):
    uid,rid = ids[:2]
    q = jobs(uid)
    h = read(rid)
    assert h["inputs"][0]==uid and h["arms"]==list(ARMS) and h["cap"]==LIMIT and h["calls"]==78
    assert h["n"]==len(q)==24 and len(h["checks"])==6
    ctrl = read(rid,"blind.json")
    rows = []
    seen = {}
    for x,r in zip(q,read_jsonl(parent_file(rid,"open.jsonl")),strict=True):
        expired()
        c = x["category"]
        assert x["ticket"]==r["ticket"] and x["sha256"]==r["digest"]
        assert tuple(r["arms"])==ARMS and len(r["templates"])==4
        assert seen.setdefault(c,r["templates"])==r["templates"]
        a = dict(r["arms"],blind=ctrl[c])
        for p in a.values():
            assert set(p)==set(ORDER)
            assert all(0<len(v["tokens"])<=LIMIT and v["stop"] in ("eos","cap") for v in p.values())
        rows.append((x,a))
    return h,rows


def order(rows):
    pairs = {(x["category"],v["raw"]) for x,a in rows for p in a.values() for v in p.values()}
    return sorted(pairs,key=lambda t:sha((SEED+"/"+t[0]+"/"+t[1]).encode()))


def main():
    ids = parents()
    h,rows = collect(ids)
    p = OUT/"review.jsonl"
    unique = order(rows)
    with p.open("x") as stream:
        for i,(c,s) in enumerate(unique):
            print(json.dumps(dict(item=i,category=c,text=s),separators=(",",":"),ensure_ascii=False),file=stream)
    save("summary.json",dict(inputs=ids,n=len(rows),model=h["model"],unique=len(unique),seed=SEED,
                             categories=Counter(c for c,s in unique),digest=sha(p.read_bytes())))


if __name__=="__main__":
    main()
