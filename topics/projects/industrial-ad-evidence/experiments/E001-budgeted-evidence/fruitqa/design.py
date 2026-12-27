"""NO01. Anonymous real-image inventories. No original multiple-choice wording at inference."""
import json,re
from collections import defaultdict

from common import OUT,save,sha,parent_file,read_jsonl
from locofields.data import SAFE,fields,queries
from scorecard import read,parents,table

SEED = "NO01/20261227"
CAP = 12
ARMS = ("full","mean","raster","small")
NUMERIC = ("nectarines","tangerines","total")
RECORD = ("both","reverse")
DECISIONS = ("more_n","more_t","equal","mixed","two","three")
KEYS = NUMERIC+RECORD+DECISIONS
WORDS = tuple("0123456789")+("Yes","No")


def qa():
    context = ("The breakfast box may contain whole nectarines and whole tangerines. "
               "Ignore cereal, nuts, toppings and dried fruit. ")
    digit = " Answer with one digit only."
    record = " Write just two digits separated by a space, using 0 for an absent kind."
    yn = " Answer Yes or No only."
    rules = "Under this work order the box passes if and only if it contains "
    items = (
        "How many whole nectarines are in the box?"+digit,
        "How many whole tangerines are in the box?"+digit,
        "How many whole fruits are in the box in total?"+digit,
        "Count the whole nectarines and then the whole tangerines."+record,
        "Count the whole tangerines and then the whole nectarines."+record,
        "Are there more whole nectarines than whole tangerines?"+yn,
        "Are there more whole tangerines than whole nectarines?"+yn,
        "Are there equally many whole nectarines and whole tangerines?"+yn,
        rules+"at least one whole fruit of each kind. Does it pass?"+yn,
        rules+"exactly two whole fruits in total. Does it pass?"+yn,
        rules+"exactly three whole fruits in total. Does it pass?"+yn)
    return {k:context+q for k,q in zip(KEYS,items,strict=True)}


def targets(a,b):
    assert min(a,b)>=0 and a+b<10
    vals = [str(a),str(b),str(a+b),f"{a} {b}",f"{b} {a}"]
    comparisons = [a>b,b>a,a==b,min(a,b)>0,a+b==2,a+b==3]
    return dict(zip(KEYS,vals+["Yes" if ok else "No" for ok in comparisons],strict=True))


def parse(k,raw):
    v = raw.strip().removesuffix(".")
    if k in RECORD:
        return " ".join(v.split()) if re.fullmatch(r"[0-9]\s+[0-9]",v) else ""
    if k in NUMERIC:
        return v if re.fullmatch(r"[0-9]",v) else ""
    assert k in DECISIONS
    return v.capitalize() if re.fullmatch("yes|no",v,re.I) else ""


def design(run):
    groups = defaultdict(list)
    pop = fields(run)
    q = {r["ticket"]:r for r in queries(run)}
    for d in pop:
        f = d["attributes"]
        if d["category"]!="breakfast_box" or "nectarines" not in f:
            continue
        assert d["name"] and len(d["names"])==1 and d["kind"]=="logical_anomalies"
        assert d["status"]=="abnormal"
        qty = (f["nectarines"],f["tangerines"])
        assert f["total"]==sum(qty)
        groups[qty].append(d)
    assert len(groups)>1
    inventory,sel,truth = [],[],[]
    for qty,items in sorted(groups.items()):
        keep = sorted(items,key=lambda t:sha((SEED+"/"+t["ticket"]).encode()))[:CAP]
        inventory.append(dict(nectarines=qty[0],tangerines=qty[1],total=sum(qty),available=len(items),
                              selected=len(keep),mf=sum(int(x["mf"]) for x in keep),
                              mu=sum(int(x["mu"]) for x in keep)))
        for x in keep:
            key = x["ticket"]
            truth.append(dict(ticket=key,qty=qty,name=x["name"],mf=x["mf"],mu=x["mu"]))
            sel.append(q[key])
    assert len(sel)==len({d["sha256"] for d in sel})
    return sorted(sel,key=lambda r:r["ticket"]),sorted(truth,key=lambda r:r["ticket"]),inventory


def images(run):
    meta = read(run)
    assert meta["seed"]==SEED and meta["prompts"]==qa() and meta["cap"]==CAP
    path = parent_file(run,"inputs.jsonl")
    assert sha(path.read_bytes())==meta["digest"]
    data = read_jsonl(path)
    assert len(data)==meta["n"]
    assert all(set(x)==set(SAFE) and x["category"]=="breakfast_box" for x in data)
    assert len(set(x["ticket"] for x in data))==len(data)
    return data


def main():
    ids = parents()
    data,truth,inv = design(ids[0])
    table("counts.csv",inv)
    for filename,rows in (("inputs",data),("targets",truth)):
        with (OUT/(filename+".jsonl")).open("x") as f:
            for r in rows:
                print(json.dumps(r,separators=(",",":"),sort_keys=True),file=f)
    save("summary.json",dict(inputs=ids,n=len(data),seed=SEED,cap=CAP,prompts=qa(),
              digest=sha((OUT/"inputs.jsonl").read_bytes()),targets=sha((OUT/"targets.jsonl").read_bytes())))


if __name__=="__main__":
    main()
