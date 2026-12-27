"""MF00b. Frozen development panel. No answer, box size or model output enters selection."""
from collections import Counter, defaultdict
from io import BytesIO
import json
from pathlib import Path
from itertools import zip_longest

from PIL import Image
from common import OUT, expired, parent_file, read_jsonl, save, sha
from multitask.release import D, SOURCES, TASKS, MMAD_SHA, manifest
from scorecard import parents, read, table

SEED = "MF01.v1/20261227"


def key(r):
    if r["source"] == "GoodsAD":
        return (r["source"],r["category"],Path(r["id"]).name.split("_",1)[0])
    return (r["id"],)


def order(r):
    return sha((SEED+"/"+r["id"]).encode())


def rgb(r,ref=False):
    k,d = ("reference","reference_sha256") if ref else ("image","sha256")
    p = Path(r[k])
    assert p.resolve().is_relative_to(D/"images")
    blob = p.read_bytes()
    if sha(blob) != r[d]:
        raise ValueError("changed MMAD asset")
    with Image.open(BytesIO(blob)) as im:
        return im.convert("RGB")


def pick(rows,used,seen,n):
    pools = defaultdict(list)
    for r in sorted(rows,key=order):
        pools[r["category"]].append(r)
    groups = sorted(pools.values(),key=lambda g:order(g[0]))
    chosen = []
    for block in zip_longest(*groups):
        for r in block:
            if not r or key(r) in used or r["reference_sha256"] in seen:
                continue
            used.add(key(r))
            seen.add(r["reference_sha256"])
            chosen.append(r)
            if len(chosen)==n:
                return chosen
    raise ValueError(f"only {len(chosen)} candidates for {n}")


def select(rows):
    shared = {r["sha256"] for r in rows}&{r["reference_sha256"] for r in rows}
    excluded = [r for r in rows if {r["sha256"],r["reference_sha256"]}&shared]
    eligible = [r for r in rows if not {r["sha256"],r["reference_sha256"]}&shared]
    used,refs = set(),set()
    output = []
    for src in SOURCES:
        for group,n,target in (("abnormal",24,set(TASKS[:5])),("normal",12,{TASKS[0],*TASKS[5:]})):
            pool = [r for r in eligible if r["source"]==src and r["status"]==group
                    and {q["task"] for q in r["questions"]} == target]
            for j,r in enumerate(pick(pool,used,refs,n)):
                output.append(dict(id=r["id"],rank=j,sha=r["sha256"],ref=r["reference_sha256"],
                                   pilot=j<(4 if group=="abnormal" else 2)))
    assert len(used)==len(refs)==len(output)==144
    return shared,excluded,output


def panel(run,mode="all",subset="0123"):
    assert mode in {"all","pilot","rest"} and len(set(subset))==len(subset) and subset
    rows = manifest()
    byid = {r["id"]:r for r in rows}
    _,_,frozen = select(rows)
    assert read_jsonl(parent_file(run,"panel.jsonl")) == frozen
    return [byid[r["id"]] for r in frozen if (mode=="all" or r["pilot"]==(mode=="pilot"))
            and str(SOURCES.index(byid[r["id"]]["source"])) in subset]


def main():
    src = parents()[0]
    assert read(src)["manifest"]==MMAD_SHA
    rows = manifest()
    shared,excluded,chosen = select(rows)
    assert len(shared)==2 and len({r["id"] for r in excluded})==len(excluded)
    matches,summary = [],[]
    for i,h in enumerate(sorted(shared)):
        q = [r for r in rows if r["sha256"]==h]
        t = [r for r in rows if r["reference_sha256"]==h]
        assert len(q)==1 and t
        same = rgb(q[0])
        for x in t:
            other = rgb(x,True)
            assert same.size==other.size and same.tobytes()==other.tobytes()
        matches.append(dict(group=i,source=q[0]["source"],status=q[0]["status"],
                           queries=len(q),ref_uses=len(t),same_pair=sum(x["sha256"]==h for x in t),
                           used_by_normal=sum(x["status"]=="normal" for x in t),
                           used_by_abnormal=sum(x["status"]=="abnormal" for x in t)))
    byid = {r["id"]:r for r in rows}
    out = [byid[r["id"]] for r in chosen]
    for role,p in (("query",False),("reference",True)):
        for r in out:
            expired()
            assert rgb(r,p).width>0
    for source in SOURCES:
        for kind in ("normal","abnormal"):
            for pilot in (True,False):
                g = [r for r,s in zip(out,chosen,strict=True) if r["source"]==source and r["status"]==kind
                     and s["pilot"]==pilot]
                summary.append(dict(source=source,kind=kind,part="pilot" if pilot else "rest",n=len(g),
                                    categories=len({r["category"] for r in g}),
                                    tasks=sum(len(r["questions"]) for r in g)))
    for name,data in (("panel",chosen),("excluded",excluded)):
        with (OUT/(name+".jsonl")).open("x") as f:
            for r in data:
                print(json.dumps(r,sort_keys=True,ensure_ascii=False),file=f)
    table("overlap.csv",matches)
    table("cohort.csv",summary)
    save("summary.json",dict(inputs=parents(),seed=SEED,manifest=MMAD_SHA,panel=sha((OUT/"panel.jsonl").read_bytes()),
                             images=len(out),questions=sum(len(r["questions"]) for r in out),
                             pilot=sum(s["pilot"] for s in chosen),excluded=len(excluded),shared=len(shared),
                             statuses=dict(Counter(x["status"] for x in excluded))))


if __name__=="__main__":
    main()
