"""PM02. Read one version of the visual prefix. Match opposing halves and types after decoding."""
from statistics import mean
from collections import defaultdict

from common import parent_file,read_jsonl,save,sha
from phrasebox.generate import CAP,PROMPT
from pointqa.boxrules import center,evaluate
from reportbank.bank import SINGLE,WIDTH,check_prefix
from reportbank.score import score,summary
from scorecard import parents,read,table,metric,dump_metrics
from unprompted.rubric import classify


def collect(ids):
    lock,of,base = ids[:3]
    assert read(lock)["inputs"][1]==of and read(base)["inputs"][1]==lock
    before = read(base)["inputs"][2:4]
    key = read_jsonl(parent_file(lock,"locked.jsonl"))
    ref = {r["ticket"]:r for r in read_jsonl(parent_file(of,"labels.jsonl")) if r["order"]==0}
    rows = []
    controls = []
    for rid in ids[3:5]:
        h = read(rid)
        j,m = map(int,h["part"].split("/"))
        assert h["inputs"][2:4]==[before[j],base] and m==2
        assert h["seen"]==list(range(j,24,m)) and h["cap"]==CAP and h["prompt"]==PROMPT
        path = parent_file(rid,"single.jsonl")
        assert sha(path.read_bytes())==h["digest"]
        controls.append(h["control"])
        earlier = read_jsonl(parent_file(before[j],"reports.jsonl"))
        for i,arm,old in zip(h["seen"],read_jsonl(path),earlier,strict=True):
            ticket = arm["ticket"]
            r = ref[ticket]
            truth = key[i]["truth"]
            assert key[i]["ticket"]==old["ticket"]==ticket
            assert arm["image"]==key[i]["sha256"]==r["image"]
            assert arm["meta"]["F"]["digest"]==old["meta"]["F"]["digest"]
            a = arm["arms"]
            assert tuple(a)==SINGLE and a["FFF"]==old["arms"]["FFF"] and a["OOO"]==h["control"]["control"]
            assert h["control"]["before"]==arm["meta"]["O"]["digest"]
            check_prefix(a)
            all_arms = {**old["arms"],**a}
            scores = {}
            for k,v in all_arms.items():
                d = score(v,truth)
                x = d["trigger"] if d["trigger"] is not None else d["tokens"]
                assert d["work"]==[n*WIDTH[w] for n,w in zip((175,x-1,d["tokens"]-x),k,strict=True)]
                strict = d["box"] if d["valid"] else None
                hit,_,iou,_,half = evaluate(strict,[truth])
                assert d["hit"]==hit
                axis = "xy".index(r["axis"])
                side = -1 if strict is None else int(center(strict)[axis]>=.5)
                assert int(center(truth)[axis]>=.5)==r["where"]
                kind = classify(r["category"],"kind",d["label"] or "",broad=True)
                where = classify(r["category"],"where",d["label"] or "")
                d.update(iou=iou,half=half,side=int(r["where"]==side),name=int(kind==r["defect"]),
                    label_side=where,agreement=int(where==side and where>=0))
                scores[k] = d
            rows.append((r["category"],scores,r))
    assert controls[0]==controls[1]
    assert len({r["ticket"] for c,x,r in rows})==len(rows)==24
    assert len({r["image"] for c,x,r in rows})==24
    return rows


def other(rows):
    out = []
    for a in rows[0][1]:
        same = defaultdict(dict)
        for c,x,r in rows:
            same[c,r["defect"]][r["where"]] = x[a]
        assert len(same)==12 and all(set(w)=={0,1} for w in same.values())
        d = [s[a] for c,s,r in rows]
        joint = lambda k:sum(x[0][k] and x[1][k] for x in same.values())
        out.append(dict(arm=a,n=len(d),valid=sum(x["valid"] for x in d),hit=sum(x["hit"] for x in d),
            iou=mean(x["iou"] for x in d),iou50=sum(x["half"] for x in d),
            correct_side=sum(x["side"] for x in d),both_sides=joint("side"),both_hit=joint("hit"),
            distinct_label=len({x["label"] for x in d if x["label"]}),
            same_label=sum(w[0]["label"]==w[1]["label"] for w in same.values()),
            name=sum(x["name"] for x in d),name_and_hit=sum(x["name"]*x["hit"] for x in d),
            side_in_label=sum(x["label_side"]>=0 for x in d),side_agrees=sum(x["agreement"] for x in d)))
    return out


def main():
    ids = parents()
    rows = collect(ids)
    stats = summary(rows,SINGLE,True)
    del stats["controls"]
    stats["ground"] = other(rows)
    for name,items in stats.items():
        table(name+".csv",items)
    save("summary.json",dict(inputs=ids,n=len(rows),arms=SINGLE,one_blind_output=True,full_identical=24))
    dump_metrics([metric("PM02-location","development24",r["arm"],"strict_center_hit",
                       r["hit"],"images","quality.csv") for r in stats["quality"]])


if __name__=="__main__":
    main()
