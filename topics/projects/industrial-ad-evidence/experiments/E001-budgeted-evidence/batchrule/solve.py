"""OU03. Apply one fixed, external rule grammar to different two-question records."""
from itertools import product
import numpy as np

from batchrule.design import COLORS,FACTORS,LETTERS,evidence,code
from batchrule.freeze import retrieve
from batchrule.measure import TRANSITIONS,stratum
from common import expired,parent_file,read_jsonl,save
from scorecard import dump_metrics,metric,parents,read,table
from slotqa.design import METHODS,questions,panel
from slotqa.measure import parse
from temporalqa.freeze import restore

PAIRS = {"slots":("upper","lower"),"number_lower":("count","lower"),"number_upper":("count","upper")}
ARM = ("full","mean","body","mean_pivot","mean_query")


def field(k,value):
    if value=="?":
        return None
    return int(value) if k=="count" else int(value!="E")


def state(keys,v):
    """Derive two occupancy bits using no identity or dataset-level count priors."""
    a,b = (field(k,v[k]) for k in keys)
    if a is None or b is None:
        return None
    if keys[0]=="count":
        if a-b not in (0,1):
            return None
        return (a-b,b) if keys[1]=="lower" else (b,a-b)
    return (a,b)


def solve(examples):
    """Require consistency with every measured example. Neither impute missing readings nor break ties."""
    if any(x is None for x,y in examples):
        return []
    return [(r,j) for r,j in product(range(2),repeat=2)
             if all(LETTERS[j^(1-x[r])]==y for x,y in examples)]


def apply_rule(candidates,bits):
    if bits is None:
        return "?"
    labels = {LETTERS[j^(1-bits[r])] for r,j in candidates}
    return labels.pop() if len(labels)==1 else "?"


def selection(a,role):
    if a.startswith("mean_"):
        return "full" if a[5:]==role else "mean"
    return a


def inputs(ids):
    uid,rid = ids[:2]
    atlas,verify = read(uid)["inputs"][:2]
    rows = panel(atlas)
    h = read(rid)
    assert h["inputs"][0]==atlas and h["prompts"]==questions() and h["methods"]==list(METHODS)
    out = {}
    labels = {r["ticket"]:r for r in restore(verify,"labels")}
    counts = []
    for x,r in zip(rows,read_jsonl(parent_file(rid,"read.jsonl")),strict=True):
        ticket = x["ticket"]
        assert r["ticket"]==ticket and r["sha256"]==x["sha256"] and not r["repair"]
        for arm,info in r["arms"].items():
            z = info["answers"]
            bits = {k:parse(k,z[k]) for k in ("count","upper","lower")}
            lengths = dict(zip(questions(),info["text"],strict=True))
            a = labels[ticket]["slots"]
            gold = tuple(int(k!="E") for k in a)
            for method,keys in PAIRS.items():
                obs = state(keys,bits)
                cost = dict(rows=len(info["ix"])*2,words=sum(lengths[k] for k in keys),
                            tokens=sum(len(z[k]["tokens"]) for k in keys))
                out[ticket,method,arm] = obs,cost
                counts.append(dict(arm=arm,field=method,truth=a,valid=int(obs is not None),hit=int(obs==gold),**cost))
    return out,counts


def run_rule(q,demo,key,states,a,pair):
    db = {}
    for f in FACTORS:
        r,j,t,o = f
        ex = []
        cost = []
        for kind,s,label in evidence(r,j,t,o):
            z,stats = states[demo[s]["ticket"],pair,selection(a,kind)]
            ex.append((z,label))
            cost.append(stats)
        laws = solve(ex)
        b,c = states[key,pair,selection(a,"query")]
        cost.append(c)
        p = apply_rule(laws,b)
        truth = code(q,r,j)
        db[f] = dict(label=p,correct=int(p==truth),valid=int(p!="?"),query_valid=int(b is not None),
                    unique=int(len(laws)==1),consistent=int((r,j) in laws),identified=int(laws==[(r,j)]),
                    **{k:sum(z[k] for z in cost) for k in ("rows","words","tokens")})
    return db


def grade(ids,states,counts,measured,methods,title):
    q,t,demos = retrieve(ids[0])
    fields,main_rows,swaps,rule_rows = [],[],[],[]
    for arm,method in product(measured,PAIRS):
        for unit in ("all","FT","EE","ET","FE","TF"):
            g = [r for r in counts if r["arm"]==arm and r["field"]==method and unit in ("all",r["truth"])]
            fields.append(dict(arm=arm,field=method,state=unit,n=len(g),
                             **{k:sum(r[k] for r in g) for k in ("valid","hit","rows","words","tokens")}))
    for arm,method in product(methods,PAIRS):
        expired()
        grids = [run_rule(y["state"],demos[x["demo"]],x["ticket"],states,arm,method)
                for x,y in zip(q,t,strict=True)]
        distinct = {}
        for x,db in zip(q,grids):
            for (r,j,t0,o),v in db.items():
                key = (x["demo"],r,j,t0)
                z = {k:v[k] for k in ("unique","consistent","identified")}
                assert distinct.setdefault(key,z)==z
        assert len(distinct)==24
        rule_rows.append(dict(arm=arm,field=method,n=len(distinct),
                        **{k:sum(v[k] for v in distinct.values()) for k in ("unique","consistent","identified")}))
        for phase,g in product(("pilot","rest","all"),("change","fixed")):
            selected = [db for y,db in zip(t,grids) if phase in ("all",y["split"]) and stratum(y["state"])==g]
            rows = [z for db in selected for z in db.values()]
            meta = dict(arm=arm,field=method,phase=phase,group=g,photos=len(selected))
            main_rows.append(dict(**meta,n=len(rows),**{k:sum(v[k] for v in rows) for k in ("valid","correct","query_valid")},
                            **{k:np.mean([v[k] for v in rows]) for k in ("rows","words","tokens")}))
            for tag in ("change_photo","change_label"):
                u = [(db[f],db[tuple(z^k for z,k in zip(f,TRANSITIONS[tag]))]) for db in selected for f in FACTORS if not f[0]]
                swaps.append(dict(**meta,intervention=tag,pairs=len(u),valid=sum(a["valid"]*b["valid"] for a,b in u),
                          both=sum(a["correct"]*b["correct"] for a,b in u),
                          changed=sum(a["valid"]*b["valid"]*int(a["label"]!=b["label"]) for a,b in u)))
    for k,g in (("records",fields),("laws",rule_rows),("tasks",main_rows),("switches",swaps)):
        table(k+".csv",g)
    dump_metrics([metric(title,"mmad",r["arm"]+"."+r["field"],"switched both correct",
                r["both"],"count","switches.csv") for r in swaps
                if r["phase"]=="all" and r["group"]=="change" and r["intervention"]=="change_photo"])
    save("summary.json",dict(inputs=ids,n=len(t),pairs=PAIRS,methods=methods))


def main():
    ids = parents()
    grade(ids,*inputs(ids),METHODS,ARM,"OU03 external rule")


if __name__=="__main__":
    main()
