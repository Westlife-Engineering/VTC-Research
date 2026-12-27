"""OK03. Estimate axis-dependent readout changes under query permutations, one item per cell."""
from collections import defaultdict
import csv
from itertools import product
from pathlib import Path
import runpy

import numpy as np
from amend.panel import SETS
from common import expired,parent_file,read_jsonl,save
from queryfields.design import CAP,KEYS
from queryfields.measure import analyze,MODES,ROLES,VARY,pair_index,pair_stats
from queryfields.order import layout,sample
from queryfields.rotation import bit
from scorecard import parents,read,table,dump_metrics,metric


def geometry(path):
    data = list(csv.DictReader(path.open()))
    for direction in ("x","y"):
        chosen = [r for r in data if r["axis"]==direction and int(r["query"])<64]
        assert [int(r["query"]) for r in chosen]==list(range(64))
        x = np.array([float(r["mean"]) for r in chosen])
        m = np.array([float(r["mass_high"]) for r in chosen])
        for a,ids in layout().items():
            i = np.arange(64)
            yield dict(axis=direction,arm=a,displaced=int(np.count_nonzero(i!=ids)),
              distance=np.abs(i-np.array(ids)).mean(),crossings=int(np.count_nonzero(i%16//8!=np.array(ids)%16//8)),
              opposite=int(np.count_nonzero((x>.5)!=(x[ids]>.5))),r_centroid=np.corrcoef(x,x[ids])[0,1],
              r_mass=np.corrcoef(m,m[ids])[0,1],gap=np.abs(x-x[ids]).mean())


def collect(ids):
    panel,source = ids[0],ids[9]
    assert read(ids[8])["inputs"]==ids[:8]
    h = read(source)
    assert h["inputs"][:9]==ids[:9] and h["n"]==24 and h["qa"]==1152
    assert h["layout"]==layout() and len(h["checks"])==24 and h["cap"]==CAP
    labels = sample(panel)
    assert [(r["category"],r["defect"],r["where"]) for r in labels]==list(product(SETS,(0,1),(0,1)))
    old = {}
    for rot,p in enumerate((ids[4],ids[6])):
        for row in read_jsonl(parent_file(p,"read.jsonl")):
            old[rot,row["ticket"]] = row
    data = {}
    for r in read_jsonl(parent_file(source,"read.jsonl")):
        tag = r["rot"],r["ticket"]
        assert tag not in data and old[tag]["category"]==r["category"]
        base = {k:old[tag]["arms"][k] for k in ("q64","reverse64")}
        assert not set(r["arms"])&set(base)
        arms = {**base,**r["arms"]}
        assert set(arms)==set(layout())
        assert len({r["rep"] for r in arms.values()})==6
        for a,u in arms.items():
            assert set(u["answers"])==set(KEYS)
            for k,v in u["answers"].items():
                assert len(v["scores"])==4 and np.isfinite(v["scores"]).all()
                assert 0<len(v["tokens"])<=CAP and (v["tokens"][-1]==2)==(v["stop"]=="eos")
        data[tag] = {k:u["answers"] for k,u in arms.items()}
    assert set(data)=={(rot,t["ticket"]) for rot in (0,1) for t in labels}
    return h,labels,data


def current(axis,labels,data):
    tags,code = [],[]
    for t in labels:
        c = t["category"]
        rot = int(SETS[c][0]!=axis)
        tags.append((rot,t["ticket"]))
        code.append((2*t["defect"]+t["where"])^(bit(c)*rot))
    return tags,np.asarray(code),{a:analyze([data[k][a] for k in tags],code) for a in layout()}


def score(axis,labels,data,tables):
    tags,codes,d = current(axis,labels,data)
    cat = np.array([t["category"] for t in labels])
    groups = [("all",np.arange(len(cat)))]
    groups += [(c,np.flatnonzero(cat==c)) for c in SETS]
    groups += [(name,np.flatnonzero([r[0]==rot for r in tags])) for rot,name in ((0,"old"),(1,"turn"))]
    for name,ix in groups:
        for task,tag,mask in VARY:
            i,j = pair_index(cat[ix],codes[ix],mask)
            assert len(i)==len(ix)//2
            for a,u in d.items():
                summary,_ = pair_stats(u,task,ix[i],ix[j])
                tables["signal"].append(dict(axis=axis,group=name,task=task,vary=tag,arm=a,**summary))
        if name!="all":
            continue
        for a,u in d.items():
            for mode in MODES:
                for task in ROLES:
                    x = u["pred"][mode][task]
                    y = d["q64"]["pred"][mode][task]
                    t = u["truth"][task]
                    hit,ref = (x==t),(y==t)
                    tables["answers"].append(dict(axis=axis,arm=a,task=task,mode=mode,n=x.size,
                        valid=int((x>=0).sum()),hit=int(hit.sum()),whole=int(hit.all(1).sum()),
                        hit0=int(hit[:,0].sum()),hit1=int(hit[:,1].sum()),
                        changes=int((x!=y).sum()),loss=int((~hit&ref).sum()),gain=int((hit&~ref).sum())))


def differences(rows):
    values = {(r["axis"],r["group"],r["task"],r["vary"],r["arm"]):r["rank"] for r in rows}
    for task,tag,_ in VARY:
        for a,b in (("reverse64","q64"),("rows","q64"),("cols","q64"),("roll8","q64"),
                    ("roll4","q64"),("cols","rows"),("roll8","roll4")):
            def delta(axis,c):
                return values[axis,c,task,tag,a]-values[axis,c,task,tag,b]
            contrasts = {c:delta("y",c)-delta("x",c) for c in SETS}
            x,y = delta("x","all"),delta("y","all")
            assert np.isclose(np.mean(list(contrasts.values())),y-x)
            yield dict(task=task,vary=tag,arm=a,base=b,x=x,y=y,y_minus_x=y-x,**contrasts)


def main():
    tests = runpy.run_path(str(Path(__file__).resolve().parents[1]/"tests/test_queryfields_order.py"))
    names = [k for k in tests if k.startswith("test_")]
    for k in names:
        tests[k]()
    ids = parents()
    h,labels,data = collect(ids)
    tables = defaultdict(list)
    tables["geometry"] = list(geometry(parent_file(ids[7],"centers.csv")))
    for axis in ("x","y"):
        expired()
        score(axis,labels,data,tables)
    tables["effects"] = list(differences(tables["signal"]))
    tables["groups"] = [r for r in tables["signal"] if r["group"] in ("all","old","turn")]
    for name,r in tables.items():
        table(name+".csv",r)
    dump_metrics([metric("order "+r["axis"]+" "+r["task"],"mmad",r["arm"],r["mode"],r["hit"],
                  "answers","answers.csv") for r in tables["answers"]])
    save("summary.json",dict(inputs=ids,n=len(labels),tests=names,replay=len(h["checks"]),
        match=sum(t["match"] for t in h["checks"]),peak=max(t["diff"] for t in h["checks"]),
        embeddings=h["exact_embeddings"]))


if __name__=="__main__":
    main()
