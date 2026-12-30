"""Join complete, accepted arms across waves on the same sealed discovery pairs.

Some workers populate cases.csv with the leave-product-out gates for that
specific batch. Check the archived decision against both conventions, retain
both, and consistently expose the pooled estimate to inc_stats.results.
"""
from __future__ import annotations

import argparse
from collections import Counter,defaultdict
import csv
import json
from pathlib import Path

import numpy as np

from .config import digest
from .inc_account import table
from .inc_score import folds,compare
from .inc_stats import METRICS
from .runlog import write_json


BASE = ("product","camera","bin","code","v","n","D","C","rank")
WAYS = ("N","V")
FIELDS = (*BASE,*METRICS,*(s+"_"+k+"_"+z for s in WAYS for k in ("binary","type","location")
                           for z in ("truth","pred","tie","library_changed")))


def refit(rows):
    v,n = [np.array([float(x[k]) for x in rows]) for k in ("v","n")]
    g = np.array([x["product"] for x in rows])
    assert len(set(g))==18 and len(set(Counter(g).values()))==1
    answers = []
    for t in (10,5):
        ph,nf,cut = folds(v,n,g,t/100)
        answers.append((ph,nf,cut))
    return [dict((key+str(target),value) for target,(ph,nf,cut) in zip((10,5),answers)
                 for key,value in (("hit",int(ph[i])),("fp",int(nf[i])),("t",cut[group])))
            for i,group in enumerate(g)]


def verify(rows):
    assert rows
    pooled = refit(rows)
    groups = defaultdict(list)
    for i,z in enumerate(rows):
        groups[z["batch"]].append(i)
    by = {}
    for indices in groups.values():
        by.update(zip(indices,refit([rows[i] for i in indices])))
    pooled_ok = batch_ok = True
    for i,z in enumerate(rows):
        for key,value in pooled[i].items():
            pooled_ok &= float(z[key])==value
            batch_ok &= float(z[key])==by[i][key]
            z[key] = value
            z["batch_"+key] = by[i][key]
    assert pooled_ok or batch_ok
    return "both" if pooled_ok and batch_ok else "pooled" if pooled_ok else "batch"


def run(source,files,arms,refs,out):
    assert not out.exists() and set(refs)<=set(arms) and len(set(arms))==len(arms)
    data = source/"data"
    lock = data/"MANIFEST.sha256"
    manifest = digest(lock)
    names = {n:h for h,n in (l.split("  ",1) for l in lock.read_text().splitlines())}
    for name in ("pairs.jsonl","items.jsonl"):
        assert digest(data/name)==names[name]
    pairs = {p["pair_id"]:p for p in map(json.loads,(data/"pairs.jsonl").read_text().splitlines())}
    items = {x["view_id"]:x for x in map(json.loads,(data/"items.jsonl").read_text().splitlines())}
    expected = {}
    for i,p in pairs.items():
        v = items[p["visible"]["view_id"]]
        expected[i] = dict(code=v["defect_code"],bin=p["visible"]["area_bin"],
                           product=p["product"],camera=p["camera"])
    index,inputs,decisions = {},{},[]
    for f in files:
        audit = f.with_name("audit.json")
        meta = json.loads(audit.read_bytes())
        assert meta["manifest"]==manifest and meta["sha"][f.name]==digest(f)
        if "source" in meta and str(meta["source"]).startswith("/"):
            assert Path(meta["source"]).resolve()==source.resolve()
        inputs[str(f)] = dict(audit=digest(audit),cases=digest(f))
        sub = defaultdict(dict)
        with f.open(newline="") as fin:
            for r in csv.DictReader(fin):
                a,i = r["arm"],r["pair_id"]
                if a not in arms or not r.get("v"):
                    continue
                assert i not in sub[a] and all(r[k]==v for k,v in expected[i].items())
                assert float(r["D"])==float(r["v"])-float(r["n"])
                assert float(r["C"])==(float(r["v"])+float(r["n"]))/2
                r.update(batch=pairs[i].get("batch","P"))
                sub[a][i] = r
        for a,group in sorted(sub.items()):
            assert group.keys()==pairs.keys(), (f,a)
            mode = verify(list(group.values()))
            decisions.append(dict(path=str(f),arm=a,archived_gate=mode,n=len(group),duplicate=int(a in index)))
            if a in index:
                for i,z in group.items():
                    prior = index[a][i]
                    assert all(z.get(k,"")==prior.get(k,"") for k in FIELDS), (a,i)
                continue
            index[a] = group
    assert set(index)==set(arms),set(arms)-index.keys()
    results = [index[a][i] for a in arms for i in sorted(pairs)]
    # inc_score.compare counts integer events and expects missing fields to be absent.
    bits = {a:{i:{k:int(v) for k,v in row.items() if str(v) in ("0","1")}
               for i,row in group.items()} for a,group in index.items()}
    changes = []
    for r in refs:
        for a in arms:
            if a!=r:
                for row in compare(bits[r],bits[a]):
                    assert sum(row[k] for k in ("both_zero","both_one","zero_to_one","one_to_zero"))==row["n"]
                    changes.append(dict(reference=r,arm=a,**row))
    out.mkdir()
    table(out/"cases.csv",results)
    table(out/"joins.csv",decisions)
    if changes:
        table(out/"flips.csv",changes)
    write_json(out/"audit.json",dict(module=digest(__file__),source=str(source),manifest=manifest,inputs=inputs,
                 arms=arms,refs=refs,n=len(pairs),sha={p.name:digest(p) for p in out.glob("*.csv")}))
    print(len(results),"paired rows",len(decisions),"contributing tables",Counter(x["archived_gate"] for x in decisions))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("source","out"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--files",type=Path,nargs="+",required=True)
    p.add_argument("--arms",nargs="+",required=True)
    p.add_argument("--refs",nargs="*",default=[])
    run(**vars(p.parse_args()))
