"""D110i. Freeze query layouts before intervening on content. A and calibration only."""
from __future__ import annotations

from collections import Counter,defaultdict
from pathlib import Path
import csv
import json
import sys

from control import get, put, digest
from runio import rows, product
from study import path_for,select_paths,check_stop
from verify_run import readlines

R="r69_mad"
M="merger-only"
F="Full"
REPLAY="r66_typical_uen_mad"
NAMES={"R":R,"M":M,"F":F}
DOC="records/R110.md"
MATERIAL=("ids_hash","mask_hash","position_hash_full","visual_hash","n","text_rows","grid")


def config(name="D110i"):
    return dict(name=name,kind="analysis",decision=DOC,program="carrier_source.py",
                parents=["R01","R69","S01","S66"],pred=["R01","R69"],samples=["A","calibration"],
                reserve_bytes=100_000_000,code=["test_carrier.py"],
                outputs=["summary.json","layouts.jsonl","bounds.csv"])


def tables_to_csv(file,table):
    names=list(dict.fromkeys(k for r in table for k in r))
    with file.open("x") as stream:
        writer=csv.DictWriter(stream,names,lineterminator="\n")
        writer.writeheader()
        writer.writerows(table)


def stream(tag,arms):
    for p in select_paths([tag]):
        check_stop()
        for r in readlines(p):
            if r["arm"] in arms:
                yield r


def originals(inputs):
    samples={r["id"]:r for r in inputs}
    assert len(samples)==len(inputs)>0
    results=defaultdict(dict)
    for tag,arms in (("R01",{M,F}),("R69",{R})):
        for r in stream(tag,arms):
            sid=r["id"]
            if sid not in samples:
                continue
            sample=samples[sid]
            a=r["arm"]
            assert all(r[k]==sample[k] for k in ("id","sha256","role"))
            assert r["score"]==r["yes"]-r["no"]
            assert a not in results[sid] and r["n"]==576 and r["grid"]==[24,24]
            assert len(r["selected"])==(0 if a==F else 192)
            assert sorted(set(r["selected"]))==r["selected"]==sorted(r["order"])
            if sample["label"]:
                t=sample["target"][0]
                assert r["defect"]==len(t) and r["hit"]==(len(t) if a==F else len(set(t)&set(r["selected"])))
            results[sid][a]=r
    assert set(results)==set(samples)
    for evidence in results.values():
        assert set(evidence)=={M,F,R}
        left,right=evidence[R],evidence[M]
        for k in MATERIAL:
            assert left[k]==right[k]==evidence[F][k]
        assert left["branch"] in ("L","H")
        if left["selected"]==right["selected"]:
            assert all(left[k]==right[k] for k in ("yes","no","score","position_hash"))
    return results


def thresholds():
    cuts={}
    points={}
    for phase,ref,arm in (("S01",F,F),("S01",M,M),("S66",REPLAY,R)):
        s=get(path_for(phase,"out/summary.json"))
        d=get(path_for(phase,"out/details.json"))
        assert s["split"]=="A" and len(d["products"])==27
        for r in d["products"]:
            cuts[product(r),arm]=r["thresholds"][ref]["point"]
        for r in s["quality"]:
            if r["arm"]==ref:
                points[r["dataset"],arm]=r["numerator"]
    assert len(points)==6 and len(cuts)==81
    return cuts,points


def bound(sample,query,alarm):
    left,right=(set(query[a]["selected"]) for a in (R,M))
    target=set(sample["target"][0]) if sample["label"] else set()
    code=Counter(images=1,equal_position=int(left==right),shared=len(left&right),
                 same_score=int(query[R]["score"]==query[M]["score"]))
    for key,a,sel,t in (("R",R,left,right),("M",M,right,left)):
        unique=sel-t
        solo=bool(alarm[a] and not alarm[M if a==R else R])
        hit=len(unique&target)
        code.update({key+"_alarm":int(alarm[a]),key+"_only":int(solo),
                     key+"_only_same":int(solo and left==right),
                     key+"_only_any":int(solo and hit>0),
                     key+"_only_matchable":int(solo and 0<hit<=len(unique)-hit),
                     key+"_only_all":int(solo and target and target<=unique) if target else 0,
                     key+"_only_shared_hit":int(solo and bool(target&sel&t)),
                     key+"_matchable":int(0<len(sel&target)<=len(sel-target))})
    code["F_alarm"]=int(alarm[F])
    return code


def main(path):
    state=get(path)
    assert state["config"]==config(state["name"])
    data=rows(["A","calibration"])
    assert len(data)==12221
    raw=originals(data)
    cuts,points=thresholds()
    by=defaultdict(Counter)
    score=defaultdict(list)
    out=path.parent/"out"
    out.mkdir()
    with (out/"layouts.jsonl").open("x") as stream0:
        for s in data:
            r=raw.pop(s["id"])
            brief={k:s[k] for k in ("id","sha256","role")}
            brief.update(branch=r[R]["branch"],R=r[R]["selected"],M=r[M]["selected"])
            stream0.write(json.dumps(brief,sort_keys=True,separators=(",",":"))+"\n")
            if s["role"]=="calibration":
                for a in (R,M,F):
                    score[product(s),a].append(r[a]["score"])
                continue
            alarm={a:r[a]["score"]>cuts[product(s),a] for a in (R,M,F)}
            c=bound(s,r,alarm)
            kinds=["all"]+(["normal"] if not s["label"] else ["anomaly","tiny" if s["tiny"] else "other"])
            for prod in (s["product"],"*"):
                for kind in kinds:
                    by[s["dataset"],prod,kind].update(c)
    assert not raw
    assert all(sorted(v)[len(v)-len(v)//20-1]==cuts[k] for k,v in score.items()) and set(score)==set(cuts)
    for (d,a),v in points.items():
        name=next(n for n,arm in NAMES.items() if arm==a)
        for k,m in (("normal","fpr"),("anomaly","recall"),("tiny","tiny_recall")):
            assert by[d,"*",k][name+"_alarm"]==v[m]
    table=[dict(dataset=d,product=p,size=k,**v) for (d,p,k),v in sorted(by.items())]
    tables_to_csv(out/"bounds.csv",table)
    put(out/"summary.json",dict(images=len(data),parents=state["receipts"],samples=state["samples"],
          id_hash=digest([s["id"] for s in data]),cuts=len(cuts),endpoints=18,
          totals=[r for r in table if r["product"]=="*"]),new=True)


if __name__=="__main__":
    main(Path(sys.argv[1]))
