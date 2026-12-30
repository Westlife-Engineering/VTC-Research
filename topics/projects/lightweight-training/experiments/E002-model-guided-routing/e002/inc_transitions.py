"""Show paired changes by batch, size and product for two-support, same-query arms.

Take only accepted paired scores. Recompute leave-product-out thresholds on
each sealed batch. Optional external thresholds are held fixed in both sides
of the comparison. A false-positive transition to one is always an added alarm.
"""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path

from .config import digest
from .inc_account import table
from .inc_link import refit
from .runlog import write_json


def load(path, arms, seen):
    audit = path.with_name("audit.json")
    meta = json.loads(audit.read_bytes())
    assert digest(path)==meta["sha"][path.name]
    seen.update({str(f):digest(f) for f in (path,audit)})
    data = defaultdict(dict)
    with path.open(newline="") as fin:
        for row in csv.DictReader(fin):
            a,i = row["arm"],row["pair_id"]
            if a not in arms:
                continue
            assert i not in data[a]
            data[a][i] = row
    assert set(arms)==set(data)
    return data


def enrich(rows,batches,training):
    by = defaultdict(list)
    for i,z in rows.items():
        z["batch"] = batches[i]
        by[z["batch"]].append(z)
        z["fp"] = int(z["N_binary_pred"]=="Yes")
        z["hit"] = int(z["V_binary_pred"]=="Yes")
    metrics = ["hit","fp"]
    for sample in by.values():
        for z,obj in zip(sample,refit(sample)):
            z.update({"batch_"+k:v for k,v in obj.items()})
    for t in (10,5):
        metrics.extend(["batch_hit"+str(t),"batch_fp"+str(t)])
    if training:
        assert not set(training)&set(rows)
        parent = list(training.values())
        cuts = {}
        for z,y in zip(parent,refit(parent)):
            for t in ("t10","t5"):
                assert float(z[t])==y[t]
            cuts[z["product"]] = y
        for t in ("10","5"):
            metrics.extend(["fixed_hit"+t,"fixed_fp"+t])
            for z in rows.values():
                gate = cuts[z["product"]]["t"+t]
                z["fixed_t"+t] = gate
                z["fixed_hit"+t] = int(float(z["v"])>gate)
                z["fixed_fp"+t] = int(float(z["n"])>gate)
    return metrics


def run(cases,splits,reference,arms,out,parent=None):
    assert not out.exists() and reference not in arms and len(set(arms))==len(arms)
    seen, batches = {}, {}
    for f in splits:
        seen[str(f)] = digest(f)
        for i in json.loads(f.read_bytes()):
            assert i not in batches
            batches[i] = f.stem
    methods = [reference]+arms
    data = load(cases,[a+s for a in methods for s in ("",".r2")],seen)
    old = load(parent,methods,seen) if parent else {}
    for a,rows in data.items():
        assert set(rows)==set(batches)
        metrics = enrich(rows,batches,old.get(a.removesuffix(".r2")))
    transitions,sums = [],[]
    for suffix,sup in (("","R1"),(".r2","R2")):
        base = data[reference+suffix]
        for a in arms:
            rows = data[a+suffix]
            for k in metrics:
                groups = defaultdict(list)
                for i,y in rows.items():
                    x = base[i]
                    assert all(x[j]==y[j]==data[reference][i][j] for j in ("product","camera","bin","code"))
                    u,v = x[k],y[k]
                    for group in ("all","product","batch","bin"):
                        groups[(group,y.get(group,"all"))].append((u,v))
                    if u!=v:
                        side = "n" if "fp" in k else "v"
                        gate = k.replace("fp","t").replace("hit","t")
                        transitions.append(dict(reference=reference,arm=a,support=sup,metric=k,
                                    pair_id=i,batch=y["batch"],product=y["product"],camera=y["camera"],
                                    size=y["bin"],code=y["code"],delta=v-u,
                                    m0=x[side],t0=x.get(gate),m1=y[side],t1=y.get(gate)))
                for (dimension,name),result in groups.items():
                    before,after = map(sum,zip(*result))
                    add = sum(v>u for u,v in result)
                    drop = sum(v<u for u,v in result)
                    assert add-drop==after-before
                    sums.append(dict(reference=reference,arm=a,support=sup,metric=k,
                        dimension=dimension,group=name,n=len(result),before=before,after=after,added=add,dropped=drop))
    out.mkdir()
    table(out/"counts.csv",sums)
    if transitions:
        table(out/"changes.csv",transitions)
    write_json(out/"audit.json",dict(module=digest(__file__),inputs=seen,
        sha={p.name:digest(p) for p in out.glob("*.csv")},arms=arms,ref=reference,metrics=metrics))
    print(len(transitions),"changes",len(sums),"subgroups")


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("cases","parent","out"):
        cli.add_argument("--"+name,type=Path,required=name!="parent")
    cli.add_argument("--splits",type=Path,nargs="+",required=True)
    cli.add_argument("--reference",required=True)
    cli.add_argument("--arms",nargs="+",required=True)
    run(**vars(cli.parse_args()))
