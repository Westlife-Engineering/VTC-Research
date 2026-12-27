"""Manual visual and wording review of the frozen 48. No generated answers involved."""
from collections import Counter
from common import parent_file,read_jsonl,save,sha
from locofields.freeze import dump
from repairqa.design import PARTS,STANDARD,WORDS,qa,inventory
from repairqa.audit import select
from scorecard import parents,read,table

# Assistant counting of view01 through view12 (row-major within each)
# before opening the per-image mask names or original answers. Four digits
# in PARTS order per bag with one ASCII space between bags.
VISIBLE="278cb52745a9c001253404853500732e407eb79592272dbf2e9a09fd1706d1b5"
# Qualitative coding fixed on these 48 original description answers only.
CONFLICT={30:"additional_nut_claim",48:"fewer_washers_claim"}
BOTH={19,22,31,35,36,38,39,43}
DIRECTION={1,2,4,7,13,14,16,18,20,21,23,26,27,28,32,33,40,41,44,45}


def review(i):
    if i in CONFLICT:
        return "conflict"
    if i in BOTH:
        return "target_direction"
    if i in DIRECTION:
        return "direction"
    return "insufficient"


def main():
    ids=parents()
    run,audit=ids[:2]
    h=read(audit)
    assert h["inputs"]==[run] and h["n"]==48
    path=parent_file(audit,"context.jsonl")
    assert sha(path.read_bytes())==h["context"]
    rows=read_jsonl(path)
    assert len({r["stem"] for r in rows})==1 and all(r["task"]=="Defect Description" for r in rows)
    normals,keep=select(run)
    assert [p["ticket"] for p in normals]==h["normal"]
    checked=[]
    for i,(r,p) in enumerate(zip(rows,keep,strict=True),1):
        assert i==r["sequence"] and r["ticket"]==p["ticket"]
        assert r["part"]==p["attributes"]["part"] and r["delta"]==p["attributes"]["delta"]
        r.update(q004=review(i),extra=CONFLICT.get(i,""),qty=inventory(r["part"],r["delta"]))
        checked.append("".join(map(str,r["qty"])))
    assert sha(" ".join(checked).encode())==VISIBLE
    assert rows[29]["answer"].lower().endswith("extra nut") and rows[47]["answer"].lower().endswith("fewer washers")
    reviewrows=[]
    for part in PARTS:
        for sign in (-1,1):
            g=[r for r in rows if r["part"]==part and r["delta"]==sign]
            assert len(g)==6
            reviewrows.append(dict(part=part,delta=sign,n=len(g),match=len(g),mf=sum(r["mf"] for r in g),
                      mu=sum(r["mu"] for r in g),**{k:sum(r["q004"]==k for r in g)
                           for k in ("target_direction","direction","insufficient","conflict")}))
    table("check.csv",reviewrows)
    save("summary.json",dict(inputs=ids,visible=VISIBLE,normal=STANDARD,n=len(rows),digest=h["digest"],
                            words=WORDS,prompts=qa(),review=dump("review",rows),
                            wording=dict(Counter(r["q004"] for r in rows))))


if __name__=="__main__":
    main()
