"""MU02. Lock original options and geometry before any model output is read."""
from collections import Counter
import json
import unittest
from pathlib import Path
from common import OUT,save,sha
from geometrycheck.rules import coords,describe,evaluate,mid,displacement
from identical.freeze import restore
from identical.count import split
from multitask.release import load,BOX
from scorecard import parents,table


def side(row,pair,k,boxes,opts,anchors,actual):
    source,= [q for q in row["questions"] if q["id"]==pair["questions"][k]]
    stem,raw,target=split(source)
    assert sorted(opts)==sorted(raw) and source["task"]=="Defect Localization"
    assert stem.strip()=="Question: There is a defect in the object. Where is the defect?"
    assert target==opts[actual] and row["id"]==pair["images"][k]
    b=boxes.get(row["id"])
    if b:
        assert b["image_path"]==row["id"] and b["category"]==row["category"]
    flag,rects=coords(b)
    verdicts=[evaluate(rects,a) for _,a in anchors]
    answer=verdicts[actual]
    def letters(code):
        return "".join("ABCD"[j] for j,z in enumerate(verdicts) if z["state"]==code)
    unique=answer["state"]=="support" and len(letters("opposed"))==3
    ys=[[float(mid(r[i])) for r in rects] for i in range(2)]
    stats=dict(rank=pair["rank"],source=row["source"],side=k,kind=anchors[actual][0],word=target,
               native=source["answer"],common="ABCD"[actual],boxes=len(b.get("gt_boxes",[])) if b else 0,
               status=flag,cx=" ".join(f"{c:.6f}" for c in ys[0]),cy=" ".join(f"{c:.6f}" for c in ys[1]),
               support=letters("support"),opposed=letters("opposed"),unclear=letters("unclear"),
               unavailable=letters("unavailable"),gold=answer["state"],axis=answer["disputed"],
               unique=unique,edge=answer["edge"],thirds=answer["thirds"])
    return rects,stats,dict(id=row["id"],original=raw,answer=target,status=flag,box=b,verdicts=verdicts)


def inspect(pair,rows,boxes):
    ref,mirror=pair["views"]
    opts=ref["options"]
    assert len(opts)==4 and len(set(opts))==4
    anchors=[describe(w) for w in opts]
    x,y=["ABCD".index(v) for v in ref["targets"]]
    assert x!=y and mirror["targets"]==ref["targets"][::-1]
    assert mirror["options"][y]==opts[x] and mirror["options"][x]==opts[y]
    bundles=[side(row,pair,k,boxes,opts,anchors,j) for k,(row,j) in enumerate(zip(rows,(x,y),strict=True))]
    a,b=[v[0] for v in bundles]
    left,right=[v[1] for v in bundles]
    result=displacement(a,b,anchors[x][1],anchors[y][1])
    frame=all(k=="frame" for k,_ in anchors)
    endpoints=anchors[x][0]==anchors[y][0]=="frame"
    valid=left["status"]==right["status"]=="ok"
    phase=("invalid" if not valid else "nonframe" if not frame else
           "opposed" if "opposed" in (left["gold"],right["gold"]) else
           "support" if left["gold"]==right["gold"]=="support" else "unclear")
    direction=result["outcome"] if endpoints and valid else "unavailable"
    strict=phase=="support"
    d=dict(rank=pair["rank"],source=pair["source"],raw=pair["same_order"],pilot=pair["pilot"],frame=frame,
           endpoints=endpoints,multi=max(left["boxes"],right["boxes"])>1,valid=valid,
           left=left["word"],right=right["word"],targets="".join(ref["targets"]),menu=" | ".join(opts),
           L=left["gold"],R=right["gold"],phase=phase,direction=direction,
           unique=strict and left["unique"] and right["unique"],
           edge=strict and left["edge"] and right["edge"],
           thirds=frame and left["thirds"] and right["thirds"],
           core=strict and direction=="forward",**result)
    unit=dict(uid=pair["uid"],images=pair["images"],anchors=anchors,sides=[v[2] for v in bundles],summary=d)
    return unit,d,[left,right]


def checks():
    tests=unittest.defaultTestLoader.discover(str(Path(__file__).resolve().parents[1]/"tests"),
            pattern="test_geometrycheck.py")
    result=unittest.TextTestRunner(verbosity=2).run(tests)
    assert result.wasSuccessful() and result.testsRun>=5
    return result.testsRun


def rebuild(frozen):
    pairs=[(d,r) for d,r in restore(frozen) if d["task"]=="loc"]
    assert len(pairs)==40 and len({im for d,r in pairs for im in d["images"]})==80
    boxes=load("mmad_bbox.json",BOX)
    return [inspect(d,r,boxes) for d,r in pairs]


def main():
    ntests=checks()
    frozen,=parents()
    outcomes=rebuild(frozen)
    units,details,sides=zip(*outcomes,strict=True)
    assert [d["rank"] for d in details]==list(range(40))
    with (OUT/"locked.jsonl").open("x") as f:
        for row in units:
            print(json.dumps(row,ensure_ascii=False,sort_keys=True,allow_nan=False),file=f)
    table("pairs.csv",details)
    all_sides=[r for z in sides for r in z]
    table("sides.csv",all_sides)
    out=[]
    for k,v in (("all",True),("raw",True),("raw",False),("multi",False),("multi",True),
                ("frame",True),("endpoints",True),("frame",False),
                *(("phase",u) for u in ("support","unclear","opposed","nonframe")),
                *(("source",s) for s in sorted({d["source"] for d in details}))):
        s=[d for d in details if k=="all" or d[k]==v]
        out.append(dict(group=k,value=v,n=len(s),
             **{field:sum(t[field] for t in s) for field in ("frame","endpoints","valid","multi","core","unique","edge","thirds")},
             **{field:sum(t["phase"]==field for t in s) for field in ("support","unclear","opposed","nonframe","invalid")},
             **{"move_"+field:sum(t["direction"]==field for t in s) for field in ("forward","unclear","reverse","unavailable")},
             **{"proxy_"+field:sum(t["outcome"]==field for t in s) for field in ("forward","unclear","reverse","unavailable")},
             zero_margin=sum(t["zero"] and t["endpoints"] for t in s),
             any_opposite=sum(bool(t["opposite"]) and t["endpoints"] for t in s)))
    table("summary.csv",out)
    save("summary.json",dict(parent=frozen,items=len(outcomes),images=len(all_sides),
       box_sha=BOX,tests=ntests,roles="no model or image reads",locked=sha((OUT/"locked.jsonl").read_bytes()),
       flags=Counter(r["status"] for r in all_sides),boxes=Counter(r["boxes"] for r in all_sides),
       overall=out[0]))


if __name__=="__main__":
    main()
