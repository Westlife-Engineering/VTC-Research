"""Recompute headline Z point estimates from the published tables using only Python 3.

Run from E002 with python3 -B -m e002.inc_continuation_review. No model,
raw images, private paths or installed statistics packages are required.
This checks reported points and directions, not confidence limits or causal claims.
"""
from collections import Counter, defaultdict
import csv
from hashlib import sha256
from itertools import product
import json
from math import fsum, isclose
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]/"results/continuation"
MODELS, SUPPORTS = ("ad","qwen"), ("R1","R2")


def rows(leaf, root=ROOT):
    with (root/(leaf+".csv")).open(encoding="utf-8",newline="") as f:
        yield from csv.DictReader(f)


def close(a,b,where):
    if not isclose(float(a),float(b),abs_tol=2e-8,rel_tol=1e-8):
        raise ValueError(f"{where} reports {b}, reconstructed {a}")


def inspect_manifest(root):
    m = json.loads((root/"manifest.json").read_bytes())
    counts = m["outputs"]
    checks = dict(m["extras"])
    for k,info in counts.items():
        checks[k+".csv"] = info["sha256"]
        assert sum(1 for _ in rows(k,root))==info["records"], k
    assert {f.name for f in root.iterdir()}==set(checks)|{"manifest.json"}
    for name,expected in checks.items():
        assert sha256((root/name).read_bytes()).hexdigest()==expected, name
    return len(counts)


def sender(root):
    table = {(r["model"],r["support"],r["kind"],r["term"],r["metric"]):r["value"]
             for r in rows("sender-main",root) if r["stratum"]=="all" and r["contrast"]=="O.V-N"}
    pool = defaultdict(list)
    ids = defaultdict(set)
    for r in rows("sender-examples",root):
        m,s = r["model"],r["support"]
        assert r["pair_id"] not in ids[m,s] and r["pair_id"]!=r["peer"]
        ids[m,s].add(r["pair_id"])
        for term in ("T","P"):
            f = lambda d,k:float(r["kv_"+term.lower()+"_O"+d+"_"+k])
            diff = f("V","m")-f("N","m")
            for name,value in (("F",diff),("W",(diff>0)+.5*(diff==0)),("yes",f("V","yes")-f("N","yes"))):
                pool[m,s,term,name].append(value)
    assert len(ids)==4 and all(len(g)==351 for g in ids.values()) and len(set(map(frozenset,ids.values())))==1
    for m,s,k in product(MODELS,SUPPORTS,("F","W","yes")):
        vals = [fsum(pool[m,s,t,k])/351 for t in ("T","P")]
        for term,value in zip(("T","P","E"),[*vals,vals[0]-vals[1]]):
            close(value,table[m,s,"kv",term,k],("V1",m,s,term,k))


def full(root,name):
    """From per-product data, recreate A. From changed answers, recreate net detection and FP."""
    table = {(r["model"],r["support"],r["contrast"],r["term"],r["metric"]):r["value"]
             for r in rows(name+"-main",root)}
    cells = defaultdict(dict)
    for r in rows(name+"-products",root):
        key = r["model"],r["support"],r["contrast"],r["term"]
        assert int(r["n"])==20 and r["product"] not in cells[key]
        cells[key][r["product"]] = r
    for key,group in cells.items():
        assert len(group)==18
        for metric in ("D","C","mV","mN","V_yes","N_yes","within_auc","batch_hit10","batch_fp10"):
            close(fsum(float(x[metric]) for x in group.values())/18,table[key+(metric,)],(name,key,metric))
        if key[-1]=="A":
            d = lambda t:float(table[key[:-1]+(t,"D")])
            close(d("same")-d("shift"),d("A"),(name,key))
    net = Counter()
    events = set()
    for r in rows(name+"-flips",root):
        key = r["model"],r["support"],r["camera_mode"],r["arm"],r["side"]
        ident = key+(r["pair_id"],)
        assert ident not in events and r["before"]!=r["after"]
        events.add(ident)
        net[key] += int(r["after"]=="Yes")-int(r["before"]=="Yes")
    natural = {}
    for r in rows(name+"-answers",root):
        if r["batch"]!="all":
            continue
        m,s,t,a = r["model"],r["support"],r["camera_mode"],r["arm"]
        assert int(r["n"])==360
        for side in ("V","N"):
            k = side+"_yes"
            count = int(r[k])
            close(count/360,table[m,s,a,t,k],(name,m,s,t,a,k))
            baseline = float(table[m,s,"a",t,k])*360
            close(count-baseline,net[m,s,t,a,side],(name,"flips",m,s,t,a,side))
        if a=="a":
            natural[m,s,t] = r
    assert len(natural)==8
    return natural


def affinity(root):
    groups = defaultdict(dict)
    keys = ("model","support","gap","role","term")
    for r in rows("affinity-heads",root):
        group = groups[tuple(r[k] for k in keys)]
        assert r["head"] not in group
        group[r["head"]] = float(r["H"])
    assert len(groups)==32
    for r in rows("affinity-main",root):
        k = tuple(r[x] for x in keys)
        if k in groups and r["metric"]=="H" and r["phase"]=="live":
            g = groups.pop(k)
            assert len(g)==28
            close(fsum(g.values())/28,r["value"],("O7",k))
    assert not groups


def competition(root):
    arms = {(z["support"],z["arm"]):z for z in rows("compete-main",root)}
    events = list(rows("compete-task-deltas",root))
    for s,k in product(SUPPORTS,("V_binary","N_binary","V_type","V_location","V_joint")):
        delta = sum(int(r[k]) for r in events if r["support"]==s)
        assert delta==int(arms[s,"y"][k])-int(arms[s,"a"][k]), (s,k)


def review(root=ROOT):
    if not __debug__:
        raise RuntimeError("Run without -O")
    n = inspect_manifest(root)
    sender(root)
    a = full(root,"history")
    b = full(root,"spacing")
    assert a==b, "O5 and O6 baseline mismatch"
    affinity(root)
    competition(root)
    print(f"{n} tables. Verified V1 sender, V7 transitions, O5/O6 counts and product means, O7 head means.")


if __name__=="__main__":
    review()
