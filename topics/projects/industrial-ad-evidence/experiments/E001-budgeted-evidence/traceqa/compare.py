"""PL02. Merge only aligned views. Re-score fixed routes against unrelated masks and swap predictions."""
from collections import Counter
from itertools import combinations
import csv
import json

import numpy as np

from common import OUT, expired, parent_file, read_jsonl, save
from scorecard import parents, read, table
from traceqa.read import ARMS, COPIES, REDUCED, CAP, PROMPT, items
from traceqa.route import assess, projected, review, rotate, segment, vec
from traceqa.panel import WORDS, points
from traceqa.score import BINARY, pairs, summary, transitions, matched


def aligned(ids):
    raw = []
    meta = [read(i) for i in ids]
    panel = meta[0]["inputs"][0]
    for j,(rid,s) in enumerate(zip(ids,meta,strict=True)):
        assert s["model"]=="7B" and s["cap"]==CAP and s["prompt"]==PROMPT
        assert s["inputs"][0]==panel and (not j or s["inputs"][2]==ids[0])
        assert tuple(s["arms"])==(ARMS,COPIES,REDUCED)[j]
        rr = read_jsonl(parent_file(rid,"routes.jsonl"))
        assert len(rr)==40 and all(not d["repair"] and list(d["arms"])==s["arms"] for d in rr)
        if j:
            for a,b in zip(raw,rr,strict=True):
                assert all(a[k]==b[k] for k in ("id","turn","rgb","template"))
                a["arms"].update(b["arms"])
        else:
            raw = rr
    truth = []
    for (r,t),d in zip(items(panel),raw,strict=True):
        assert (d["id"],d["turn"])==(r["id"],t)
        p,line = points(r),np.array(r["ends"])
        if t:
            p,line = rotate(p),rotate(line)
        label = WORDS[(WORDS.index(r["word"])+2*t)%4]
        truth.append((r["category"],label,line,projected(p)))
    return raw,truth


def other(seg,truth,i):
    if seg is None:
        return 0.,0.
    region = review(seg)
    mid = np.mean(seg,axis=0)
    controls = [q for j,q in enumerate(truth) if j//2 != i//2]
    return (float(np.mean([np.linalg.norm(mid-line.mean(axis=0))<=28 for _,_,line,_ in controls])),
            float(np.mean([region[pix].mean() for _,_,_,pix in controls])))


def swaps(rows,truth):
    result = []
    indices = [i for i in range(len(truth)) if all(rows[k][i]["valid"] for k in ARMS)]
    for center in ARMS:
        for motion in ARMS:
            scores = []
            for i in indices:
                a,b = rows[center][i],rows[motion][i]
                pix = truth[i][-1]
                seg = segment(np.mean(a["predicted"],axis=0),vec(np.array(b["predicted"])))
                scores.append(float(review(seg)[pix].mean()))
            result.append(dict(center=center,vector=motion,n=len(scores),path=round(float(np.mean(scores)),6),
                               half=sum(s>=.5 for s in scores)))
    return result


def controls(rows,truth):
    # Observed midpoint held fixed across all recentered instructions.
    indices = [i for i in range(len(truth)) if all(rows[k][i]["valid"] for k in ARMS)]
    out = []
    for mode in ("full","mean","disk","turned","unrelated"):
        scores = []
        for i in indices:
            expired()
            c = np.mean(rows["full"][i]["predicted"],axis=0)
            pix = truth[i][-1]
            donors = [j for j in indices if j//2!=i//2] if mode=="unrelated" else [i]
            alternatives = []
            for j in donors:
                v = vec(np.array(rows["full" if mode=="full" else "mean"][j]["predicted"]))
                if mode=="disk":
                    v = np.zeros(2)
                elif mode=="turned":
                    v = np.array([-v[1],v[0]])
                alternatives.append(float(review(segment(c,v))[pix].mean()))
            x = np.array(alternatives)
            scores.append((x.mean(), (x>=.5).mean(), (x>rows["full"][i]["disk"]).mean(),
                           (x<rows["full"][i]["disk"]).mean()))
        path,half,wins,losses = np.mean(scores,axis=0)
        out.append(dict(center="full",vector=mode,n=len(scores),path=round(path,6),
                        half_expected=round(half*len(scores),6),beat_disk=round(wins*len(scores),6),
                        lose_disk=round(losses*len(scores),6)))
    return out


def grouped(data):
    return [{k:x[k] and y[k] for k in BINARY} for x,y in zip(data[::2],data[1::2],strict=True)]


def main():
    ids = parents()
    raw,truth = aligned(ids[:-2])
    baseline = read(ids[-2])
    old = read(ids[-1])
    assert old["inputs"][:3]==[ids[0],ids[1],ids[-2]]
    assert baseline["inputs"]==[ids[0]]
    rows = {a:[] for a in raw[0]["arms"]}
    with (OUT/"measures.jsonl").open("x") as f:
        for i,(row,(cat,label,line,pix)) in enumerate(zip(raw,truth,strict=True)):
            expired()
            for arm in rows:
                a = row["arms"][arm]
                z = assess(line,pix,label,a["answer"])
                center,path = other(z["predicted"],truth,i)
                d = dict(arm=arm,id=row["id"],rotation=row["turn"],category=cat,label=label,
                         other_center=center,other_path=path,**z)
                rows[arm].append(d)
                print(json.dumps(d,allow_nan=False),file=f)
    assert {a:summary(rows[a]) for a in ARMS}==baseline["all"]
    table("quality.csv",matched(rows))
    table("both.csv",[dict(arm=a,**pairs(v)) for a,v in rows.items()])
    table("change.csv",[dict(before=a,after=b,scope=k,**transitions(fn(rows[a]),fn(rows[b])))
           for a,b in combinations(rows,2) for k,fn in [("image",list),("pair",grouped)]])
    exchange = swaps(rows,truth)
    with parent_file(ids[-2],"quality.csv").open() as source:
        check = {r["arm"]:r for r in csv.DictReader(source) if r["subset"]=="paired_valid"}
    for row in exchange:
        arm = row["center"]
        assert row["n"]==int(check[arm]["n"])
        if arm==row["vector"]:
            assert row["path"]==float(check[arm]["path"]) and row["half"]==int(check[arm]["half"])
    table("swap.csv",exchange)
    if "energy" in rows:
        assert (OUT/"swap.csv").read_bytes()==parent_file(ids[-1],"swap.csv").read_bytes()
        control = controls(rows,truth)
        assert [c["path"] for c in control[:2]]==[r["path"] for r in exchange[:2]]
        table("controls.csv",control)
    routes = []
    for a,v in rows.items():
        z = summary(v)
        both = pairs(v)
        routes.append(dict(arm=a,visual=len(raw[0]["arms"][a]["positions"]),
            **{k:z[k] for k in ("n","valid","said","axis","center","tips","path","turn","disk","half","joint")},
            **{"pair_"+k:both[k] for k in ("n","said","center","tips","half","joint")},
            other_center_expected=round(sum(r["other_center"] for r in v),4),
            other_path=round(float(np.mean([r["other_path"] for r in v])),6)))
    table("routes.csv",routes)
    with parent_file(ids[-1],"routes.csv").open() as source:
        before = list(csv.DictReader(source))
    with (OUT/"routes.csv").open() as source:
        assert list(csv.DictReader(source))[:len(before)]==before
    save("summary.json",dict(inputs=ids,n=len(raw),words={a:Counter(str(d["word"]) for d in v)
         for a,v in rows.items()},arms=list(rows)))


if __name__=="__main__":
    main()
