"""T2. Apply the P gates to X, compare single passes with T1 policies.

The same support, products and cases are shared between the two arms.
Rows include both passes on escalation, exclude text and decoding. The
bootstrap keeps the already fitted external P cutoffs fixed.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from .config import digest
from .inc_account import table
from .inc_mid import CANDIDATES
from .inc_score import cutoff
from .inc_stats import read, bootstrap
from .inc_triage import decision, POLICIES, TARGETS
from .runlog import write_json


def length(arm):
    q,r = arm.split(".")
    return (72 if q=="q16" else 24)+int(r[3:])


def gate(train,group,target):
    if not target:
        return 0.
    val = cutoff([float(z["n"]) for z in train.values() if z["product"]!=group],target/100)
    assert {float(z["t"+str(target)]) for z in train.values() if z["product"]==group}=={val}
    return val


def summarize(indexed,ids,base,arm,sup,t):
    products,g = np.unique([base[i]["product"] for i in ids],return_inverse=True)
    assert len(products)==18
    weights = bootstrap(18,4000,42)[:,g]
    def mean(x):
        return weights @ np.asarray(x,dtype=float)/weights.sum(axis=1)
    for control in POLICIES:
        for role,k in (("V","hit"),("N","fp")):
            fixed,alt = [np.array([int(indexed[a,i,role]["yes"]) for i in ids],bool)
                         for a in (arm,control)]
            delta = mean(fixed)-mean(alt)
            l,h = np.quantile(delta[1:],[.025,.975])
            rows = mean([float(indexed[control,i,role]["rows"]) for i in ids])
            yield dict(support=sup,target=t,arm=arm,reference=control,metric=k,
                       rows=length(arm),ref_rows=rows[0],n=len(ids),yes=int(fixed.sum()),
                       ref_yes=int(alt.sum()),added=int((fixed&~alt).sum()),dropped=int((alt&~fixed).sum()),
                       contrast=delta[0],lo=l,hi=h)


def run(root,parent,out,arms=CANDIDATES,folder="mid"):
    assert not out.exists()
    inputs = {}
    for path in (root/"triage",root/folder,parent):
        audit = path/"audit.json"
        meta = json.loads(audit.read_bytes())
        inputs[str(audit)] = digest(audit)
        for name in ("cases.csv","main.csv"):
            inputs[str(path/name)] = digest(path/name)
            assert inputs[str(path/name)]==meta.get("sha",meta.get("outputs"))[name]
    prior = read(parent/"cases.csv",arms)
    scores = read(root/folder/"cases.csv")
    with (root/"triage/cases.csv").open() as fin:
        orig = list(csv.DictReader(fin))
    rows,contrasts = [],[]
    for sup,s in (("R1",""),("R2",".r2")):
        ids = sorted(scores["q16.pool"+s])
        assert len(ids) in (360,720)
        for t in TARGETS:
            earlier = [z for z in orig if z["support"]==sup and int(z["target"])==t and z["arm"] in POLICIES]
            index = {(z["arm"],z["pair_id"],z["role"]):z for z in earlier}
            assert len(index)==len(earlier)==len(POLICIES)*len(ids)*2
            for arm in arms:
                by = scores[arm+s]
                train = prior[arm]
                assert sorted(by)==ids and not set(train).intersection(ids) and len(train)==180
                cuts = {g:gate(train,g,t) for g in set(y["product"] for y in by.values())}
                for i in ids:
                    for role in ("V","N"):
                        z = by[i]
                        q = index["border",i,role]
                        assert z["product"]==q["product"] and z["camera"]==q["camera"]
                        pick = decision(z,role,cuts[z["product"]],t)
                        row = dict(support=sup,target=t,product=z["product"],camera=z["camera"],
                                   pair_id=i,role=role,arm=arm,rows=length(arm),threshold=cuts[z["product"]],
                                   answer=pick,yes=int(pick=="Yes"),invalid=int(pick=="invalid"))
                        rows.append(row)
                        index[arm,i,role]=row
                contrasts.extend(summarize(index,ids,by,arm,sup,t))
    out.mkdir()
    table(out/"decisions.csv",rows)
    table(out/"contrast.csv",contrasts)
    write_json(out/"audit.json",dict(scorer=digest(__file__),inputs=inputs,
        sha={p.name:digest(p) for p in out.glob("*.csv")},draws=4000,seed=42,n=len(ids),
        definition="yes is detection in V, false alarm in N. Interval for single-pass minus policy. "
        "ref_rows here is conditional on role. Overall cost averages both roles. 0 uses real first token."))
    print(len(rows),"fixed decisions",len(contrasts),"comparisons")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("root","parent","out"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--arms",nargs="+",choices=CANDIDATES,default=CANDIDATES)
    p.add_argument("--folder",choices=("mid","short"),default="mid")
    run(**vars(p.parse_args()))
