"""OF00. Can defect identity and location vary independently in real photographs?"""
from collections import Counter,defaultdict
import json
from pathlib import Path

from common import OUT,expired,parent_file,read_jsonl,save,sha
from multitask.release import BOX,load,manifest,geometry
from scorecard import parents,table

AXES = ("x","y")
SOURCE = "MVTec-AD"
SEED = "OF00/20261227"
THRESHOLD = 0.02


def side(box,axis,space=THRESHOLD):
    assert axis in AXES and 0<=space<.5
    i = AXES.index(axis)
    width = box["width" if not i else "height"]
    L = min(b[i] for b in box["gt_boxes"])/width
    R = max(b[i+2] for b in box["gt_boxes"])/width
    return (-1 if R<=.5-space else 1 if L>=.5+space else 0),max(.5-R,L-.5)


def population(rows,boxes,known):
    data = []
    for r in rows:
        if r["source"]!=SOURCE or r["status"]!="abnormal":
            continue
        expired()
        x = Path(r["id"])
        parts = x.parts
        assert parts[1]==r["category"]
        defect = x.parent.name
        b = boxes[r["id"]]
        n,area = geometry(b)
        a,s = side(b,"x")
        c,t = side(b,"y")
        task = {q["task"]:q for q in r["questions"]}
        label = task.get("Defect Classification")
        wording = label["options"][ord(label["answer"])-65] if label else ""
        name = sha((SEED+"/"+r["sha256"]).encode())
        data.append(dict(id=r["id"],category=r["category"],type=defect,ticket=name,root=parts[0],digest=r["sha256"],
          largest=area,boxes=n,x=a,y=c,gapx=s,gapy=t,word=wording,**{k:r["sha256"] in v for k,v in known.items()}))
    assert len({r["ticket"] for r in data})==len(data)
    return data


def main():
    ids = parents()
    known = dict(mf={r["sha"] for r in read_jsonl(parent_file(ids[0],"panel.jsonl"))},
                 mu={h for r in read_jsonl(parent_file(ids[1],"pairs.jsonl")) for h in r["digests"]})
    data = population(manifest(),load("mmad_bbox.json",BOX),known)
    summary,grid = [],[]
    groups = defaultdict(list)
    for r in data:
        groups[r["category"],r["type"]].append(r)
    for (c,t),g in sorted(groups.items()):
        row = dict(category=c,defect=t,n=len(g),mf=sum(r["mf"] for r in g),mu=sum(r["mu"] for r in g),
                   single=sum(r["boxes"]==1 for r in g))
        for axis in AXES:
            for label,u in (("lo",-1),("hi",1)):
                a = [r for r in g if r[axis]==u]
                row[axis+label] = len(a)
                row[axis+label+"1"] = sum(r["boxes"]==1 for r in a)
                row[axis+label+"F"] = sum(r["boxes"]==1 and not r["mf"] and not r["mu"] for r in a)
        summary.append(row)
    for c in sorted({r["category"] for r in data}):
        for axis in AXES:
            rows = [r for r in summary if r["category"]==c]
            for label,k in (("all",""),("single","1"),("fresh","F")):
                caps = {r["defect"]:min(r[axis+p+k] for p in ("hi","lo")) for r in rows}
                caps = {t:n for t,n in caps.items() if n}
                grid.append(dict(category=c,axis=axis,selection=label,types=len(caps),
                             capacity=sorted(caps.values(),reverse=True)[1] if len(caps)>1 else 0,
                             histogram=" ".join(f"{t}={v}" for t,v in sorted(caps.items()))))
    table("sides.csv",summary)
    table("scope.csv",grid)
    with (OUT/"candidates.jsonl").open("x") as f:
        for r in data:
            print(json.dumps(r,separators=(",",":"),ensure_ascii=False,allow_nan=False),file=f)
    save("summary.json",dict(inputs=ids,n=len(data),roots=Counter(r["root"] for r in data),
                              seed=SEED,threshold=THRESHOLD,groups=len(groups),mf=len(known["mf"]),mu=len(known["mu"])))


if __name__=="__main__":
    main()
