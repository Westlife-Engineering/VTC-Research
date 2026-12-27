"""PK01a. Classify the response to each RGB edit without refitting the vocabulary."""
from statistics import mean,median
import runpy
from pathlib import Path
from common import parent_file,read_jsonl,save,sha
from scorecard import parents,read,table

ARMS = ("full","mean")
SITES = ("own","mirror","peer","truth","own_ring","truth_ring","normal","alternate")


def measure(scores):
    out = {}
    for k,row in scores.items():
        assert len(row["original"])==len(row["pred"])
        orig,generic = [mean(scores["base"][s])-mean(row[s]) for s in ("original","generic")]
        assert all(abs(v)<100 for v in (orig,generic))
        out[k] = dict(orig=orig,generic=generic,net=orig-generic)
    return out


def collect(frozen,replay):
    rows = read_jsonl(parent_file(frozen,"locked.jsonl"))
    path = parent_file(replay,"responses.jsonl")
    h = read(replay)
    assert h["inputs"][0]==frozen and h["sha256"]==sha(path.read_bytes())
    assert len(rows)==len({r["ticket"] for r in rows})==24
    result = []
    calls = 0
    for r,v in zip(rows,read_jsonl(path),strict=True):
        assert r["ticket"]==v["ticket"] and list(v["reports"])==list(r["arms"])
        for a,z in v["reports"].items():
            label = r["arms"][a]
            assert set(z["scores"])==set(ARMS)
            if len(r["arms"])==2:
                other = v["reports"]["full" if a=="mean" else "mean"]
                assert z["keys"]["own"]==other["keys"]["alternate"]
                for site in ("base","normal","truth","truth_ring"):
                    assert z["keys"][site]==other["keys"][site]
            assert z["prefix"]+z["tails"][0]==label["tokens"][:len(z["prefix"])+len(z["tails"][0])]
            for w,s in z["scores"].items():
                assert set(s)==set(z["keys"])
                for k,u in s.items():
                    assert z["keys"][k] in v["edits"]
                    assert [len(u[p]) for p in ("original","generic")]==list(map(len,z["tails"]))
                calls += len(s)
                rec = dict(ticket=r["ticket"],product=r["category"],source=a,width=w,
                    hit=label["hit"],location=label["location"],broad=label["broad"],
                    paired=len(r["arms"])==2,effect=measure(s),
                    greedy={k:u["pred"]==z["tails"][0] for k,u in s.items()})
                if a==w:
                    rec.update(echo={k:u["rewrite"]["text"]==label["label"] and u["rewrite"]["closed"]
                                     for k,u in s.items()},
                               cap=sum(not u["rewrite"]["closed"] for u in s.values()))
                result.append(rec)
    assert calls==h["count"]
    return result


def summarize(records):
    results,contrasts,changes = [],[],[]
    for a in ARMS:
        for w in ARMS:
            items = [r for r in records if r["source"]==a and r["width"]==w]
            for name,sel in (("valid",items),("paired",[r for r in items if r["paired"]]),
                             ("no_location",[r for r in items if not r["location"]]),
                             ("hit",[r for r in items if r["hit"]]),("miss",[r for r in items if not r["hit"]])):
                if not sel:
                    continue
                head = dict(source=a,reader=w,subset=name,n=len(sel))
                sites = [k for k in SITES if all(k in r["effect"] for r in sel)]
                for k in sites:
                    m = [r["effect"][k] for r in sel]
                    row = dict(**head,site=k,**{v:round(mean(q[v] for q in m),5) for v in ("orig","generic","net")},
                            median=round(median(q["net"] for q in m),5),positive=sum(q["net"]>0 for q in m),
                            greedy_base=sum(r["greedy"]["base"] for r in sel),
                            greedy_lost=sum(r["greedy"]["base"] and not r["greedy"][k] for r in sel))
                    if a==w:
                        row.update(echo_base=sum(r["echo"]["base"] for r in sel),
                            echo_lost=sum(r["echo"]["base"] and not r["echo"][k] for r in sel),
                            echo_gain=sum(not r["echo"]["base"] and r["echo"][k] for r in sel))
                    results.append(row)
                for x,y in (("own","off"),("truth","off"),("own","mirror"),("own","peer"),
                            ("own","own_ring"),("truth","truth_ring"),("truth","own"),("own","alternate")):
                    if y=="alternate" and y not in sites:
                        continue
                    vecs = []
                    for k in ("orig","generic","net"):
                        d = [{site:v[k] for site,v in r["effect"].items()} for r in sel]
                        vecs.append([v[x]-((v["mirror"]+v["peer"])/2 if y=="off" else v[y]) for v in d])
                    net = vecs[-1]
                    contrasts.append(dict(**head,left=x,right=y,
                        orig=round(mean(vecs[0]),5),generic=round(mean(vecs[1]),5),net=round(mean(net),5),
                        median=round(median(net),5),win=sum(v>0 for v in net),loss=sum(v<0 for v in net),
                        both=sum(r["effect"][x]["net"]>max(r["effect"][k]["net"] for k in ("mirror","peer")) for r in sel)))
            if a==w:
                for r in items:
                    e = r["effect"]
                    changes.append(dict(source=a,product=r["product"],ticket=r["ticket"],
                        hit=r["hit"],location=r["location"],broad=r["broad"],**{k:round(v["net"],5) for k,v in e.items()}))
    table("responses.csv",results)
    table("contrasts.csv",contrasts)
    table("individual.csv",changes)


def paired(records):
    # The two speaker-specific peer controls can differ. This comparison uses
    # exactly the same full and mean citation centers for all four cells.
    paired = {}
    for r in records:
        if r["paired"]:
            paired.setdefault(r["ticket"],{})[(r["source"],r["width"])] = r
    assert len(paired)==20 and all(len(t)==4 for t in paired.values())
    cells = []
    diff = []
    for a in ARMS:
        for w in ARMS:
            items = [t[(a,w)] for t in paired.values()]
            for target in (*ARMS,"truth","normal"):
                k = ("own" if target==a else "alternate") if target in ARMS else target
                rows = [item["effect"][k] for item in items]
                cells.append(dict(speaker=a,reader=w,center=target,n=len(rows),
                    orig=round(mean(v["orig"] for v in rows),5),
                    generic=round(mean(v["generic"] for v in rows),5),
                    net=round(mean(v["net"] for v in rows),5),
                    median=round(median(v["net"] for v in rows),5),
                    positive=sum(v["net"]>0 for v in rows)))
            k1,k2 = ("own","alternate") if a=="full" else ("alternate","own")
            for l,r in ((k1,k2),("truth",k1),("truth",k2)):
                labels = {k1:"full",k2:"mean","truth":"truth"}
                def gap(item,key):
                    return item["effect"][l][key]-item["effect"][r][key]
                d = [gap(t,"net") for t in items]
                diff.append(dict(speaker=a,reader=w,left=labels[l],right=labels[r],n=len(d),
                    orig=round(mean(gap(t,"orig") for t in items),5),
                    net=round(mean(d),5),median=round(median(d),5),
                    positive=sum(v>0 for v in d),negative=sum(v<0 for v in d)))
    table("crossed.csv",cells)
    table("swaps.csv",diff)
    products = []
    for a in ARMS:
        for c in sorted({r["product"] for r in records}):
            items = [r for r in records if r["product"]==c and r["source"]==r["width"]==a]
            for k in ("own","truth"):
                net = [s[k]["net"]-(s["mirror"]["net"]+s["peer"]["net"])/2 for s in
                       [r["effect"] for r in items]]
                products.append(dict(source=a,product=c,site=k,n=len(items),hit=sum(r["hit"] for r in items),
                         net_vs_off=round(mean(net),5),positive=sum(v>0 for v in net)))
    table("products.csv",products)


def main():
    tests = runpy.run_path(str(Path(__file__).resolve().parents[1]/"tests/test_phrasebox.py"))
    for k in ("test_parse","test_paste","test_measure"):
        tests[k]()
    frozen,replay = parents()
    records = collect(frozen,replay)
    summarize(records)
    paired(records)
    save("summary.json",dict(inputs=parents(),n=len(records),caps=sum(r.get("cap",0) for r in records)))


if __name__=="__main__":
    main()
