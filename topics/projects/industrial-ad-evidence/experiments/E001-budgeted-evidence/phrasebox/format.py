"""PK00b. Post-hoc sensitivity to a transposition of two closing JSON brackets."""
from common import parent_file,read_jsonl,save
from phrasebox.rules import parse,window,cover
from pointqa.rules import grade
from scorecard import parents,read,table


def main():
    locked,src = parents()
    assert read(locked)["inputs"][0]==src
    rows = read_jsonl(parent_file(locked,"locked.jsonl"))
    preds = read_jsonl(parent_file(src,"phrases.jsonl"))
    assert len(rows)==len({r["ticket"] for r in rows})==24
    stats = []
    full = []
    for a in ("full","mean"):
        hit = []
        coverage = []
        changed = 0
        for r,p in zip(rows,preds,strict=True):
            assert r["ticket"]==p["ticket"]
            ans = p["arms"][a]
            item = parse(ans)
            if not item:
                assert ans["raw"].count("}]]")==1
                item = parse(dict(ans,raw=ans["raw"].replace("}]]","]}]")))
                changed += 1
            assert item
            hit.append(grade(item["center"],[r["truth"]])[0])
            coverage.append(cover(window(item["center"]),r["truth"]))
        if not full:
            full = hit
        stats.append(dict(arm=a,n=len(hit),changed=changed,hit=sum(hit),own=round(sum(coverage)/len(coverage),5),
            gained=sum(y>x for x,y in zip(full,hit)),lost=sum(y<x for x,y in zip(full,hit))))
    table("brackets.csv",stats)
    save("summary.json",dict(inputs=parents(),stats=stats))


if __name__=="__main__":
    main()
