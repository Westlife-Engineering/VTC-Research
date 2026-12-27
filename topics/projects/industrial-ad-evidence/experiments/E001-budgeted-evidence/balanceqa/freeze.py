"""OA00. Cross-check independently counted anonymous pages; freeze six quartets."""
from collections import Counter
from balanceqa.audit import members
from common import parent_file,read_jsonl,save,sha
from locofields.freeze import dump
from scorecard import parents,read,table

# Four counts (long, short, nuts, washers) in row-major image order,
# joined with one space. Fixed before looking at any individual mask label.
VISIBLE="a1f858ee31ca80daed49dfff4d4eaacc25ab7a12d0bb7f9ebd2e143bcb10210a"
LEVELS=(-2,-1,1,2)


def change(names):
    for d in LEVELS:
        high,low=("nut","washer") if d>0 else ("washer","nut")
        if abs(d)==2:
            high+="s"
            low+="s"
        if sorted(names)==sorted((f"{abs(d)}_additional_{high}",f"{abs(d)}_missing_{low}")):
            return d
    raise ValueError(names)


def main():
    ids=parents()
    panel,audit=ids[:2]
    meta=read(audit)
    p=parent_file(audit,"inputs.jsonl")
    assert meta["inputs"]==[panel] and meta["digest"]==sha(p.read_bytes())
    images=read_jsonl(p)
    cases=members(panel)
    slots={d:[] for d in LEVELS}
    counts=[]
    for x,y in zip(images,cases,strict=True):
        assert x["ticket"]==y["ticket"] and x["sha256"]==y["sha256"]
        assert sorted(y["names"])==sorted({l["name"] for m in y["masks"] for l in m["labels"]})
        d=change(y["names"])
        counts.append(f"11{2+d}{2-d}")
        slots[d].append(x["ticket"])
    assert sha(" ".join(counts).encode())==VISIBLE
    assert all(len(g)==6 for g in slots.values())
    groups=[dict(group=i,tickets=sorted(slots[d][i] for d in LEVELS)) for i in range(6)]
    assert sorted(t for g in groups for t in g["tickets"])==[r["ticket"] for r in images]
    table("blocks.csv",[dict(d=d,nuts=2+d,washers=2-d,n=len(slots[d]),
          mf=sum(int(y["mf"]) for y in cases if y["ticket"] in slots[d]),
          mu=sum(int(y["mu"]) for y in cases if y["ticket"] in slots[d])) for d in LEVELS])
    save("summary.json",dict(inputs=ids,n=len(cases),visible=VISIBLE,groups=dump("groups",groups),
        truth=dump("review",[dict(ticket=x["ticket"],qty=[int(n) for n in v])
                             for x,v in zip(images,counts,strict=True)])))


if __name__=="__main__":
    main()
